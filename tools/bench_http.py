#!/usr/bin/env python3
"""bench_http - TTFT and streamed tok/s for OpenAI-compatible servers.

Usage:
  python3 tools/bench_http.py --url http://127.0.0.1:8080 \
      --prompt-file tests/fixtures/prompt512.txt -n 128 --stream [--concurrency 1]
"""
import argparse, json, sys, time, threading, http.client

def stream_request(host, port, path, body, timeout=120):
    import socket
    t0 = time.perf_counter()
    sock = socket.create_connection((host, port), timeout=timeout)
    payload = json.dumps(json.loads(body)).encode()
    req = f"POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
    sock.sendall(req.encode() + payload)
    first_chunk = None
    tokens = 0
    buf = b""
    while True:
        try:
            chunk = sock.recv(4096)
        except (socket.timeout, ConnectionResetError):
            break
        if not chunk:
            break
        buf += chunk
        if first_chunk is None and b"data:" in buf:
            first_chunk = time.perf_counter() - t0
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.decode("utf-8", errors="replace").strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                tokens += 1
            elif line == "data: [DONE]":
                break
    total = time.perf_counter() - t0
    sock.close()
    return {"ttft_ms": first_chunk * 1e3 if first_chunk else None,
            "total_s": total, "tokens": tokens,
            "stream_tps": tokens / total if total > 0 else 0}

def nonstream_request(host, port, path, body, timeout=120):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = json.loads(resp.read())
    total = time.perf_counter() - t0
    conn.close()
    tokens = data.get("usage", {}).get("completion_tokens", 0)
    return {"ttft_ms": total * 1e3, "total_s": total, "tokens": tokens, "stream_tps": 0}

def worker(host, port, path, body, stream, results, idx):
    try:
        r = stream_request(host, port, path, body) if stream else nonstream_request(host, port, path, body)
        results[idx] = r
    except Exception as e:
        results[idx] = {"error": str(e)}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("-n", type=int, default=128, help="max_tokens")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--chat", action="store_true", help="use /v1/chat/completions")
    args = ap.parse_args()

    host, port = args.url.replace("http://", "").split(":")
    port = int(port)
    path = "/v1/chat/completions" if args.chat else "/v1/completions"

    with open(args.prompt_file) as f:
        prompt = f.read().strip()

    if args.chat:
        body = json.dumps({"model": "qwen", "messages": [{"role": "user", "content": prompt}],
                           "max_tokens": args.n, "temperature": 0, "stream": args.stream})
    else:
        body = json.dumps({"model": "qwen", "prompt": prompt,
                           "max_tokens": args.n, "temperature": 0, "stream": args.stream})

    if args.concurrency <= 1:
        r = stream_request(host, port, path, body) if args.stream else nonstream_request(host, port, path, body)
        print(json.dumps(r, indent=2))
    else:
        results = [None] * args.concurrency
        threads = [threading.Thread(target=worker, args=(host, port, path, body, args.stream, results, i))
                   for i in range(args.concurrency)]
        t0 = time.perf_counter()
        for t in threads: t.start()
        for t in threads: t.join()
        wall = time.perf_counter() - t0
        ok = [r for r in results if r and "error" not in r]
        total_tokens = sum(r["tokens"] for r in ok)
        ttfts = sorted(r["ttft_ms"] for r in ok if r.get("ttft_ms"))
        print(json.dumps({
            "concurrency": args.concurrency, "requests_ok": len(ok),
            "aggregate_tokens": total_tokens, "wall_s": round(wall, 2),
            "aggregate_tps": round(total_tokens / wall, 1) if wall > 0 else 0,
            "ttft_median_ms": round(ttfts[len(ttfts)//2], 1) if ttfts else None,
            "per_stream_tps": [round(r["stream_tps"], 1) for r in ok],
        }, indent=2))

if __name__ == "__main__":
    main()
