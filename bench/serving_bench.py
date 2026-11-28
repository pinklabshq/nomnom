#!/usr/bin/env python3
"""Real-prompt serving benchmark for nomnom and other OpenAI-compatible servers.

Measures single-stream decode and 4-stream aggregate throughput on the same
four prose windows.  The client streams, so single-stream decode excludes
prefill and time to first token; the 4-stream number is completion tokens over
wall time, which includes prefill and queueing, as a client sees it.

Example:
  python3 bench/serving_bench.py http://127.0.0.1:8096 inkling-2-mini \
      --reps 3 --tag nomnom --out bench/results/2026-11-28-fair-24gb-nomnom.json
"""

import argparse
import json
import os
import statistics
import threading
import time
import urllib.request

CHUNK_CHARS = 3000
MAX_TOKENS = 256
DEFAULT_CORPUS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'data', 'short.txt')


def completion(url, model, prompt, timeout):
    body = json.dumps({
        'model': model,
        'prompt': prompt,
        'max_tokens': MAX_TOKENS,
        'temperature': 0,
        'stream': True,
        'stream_options': {'include_usage': True},
    }).encode()
    request = urllib.request.Request(
        url + '/v1/completions', data=body,
        headers={'Content-Type': 'application/json'})
    started = time.time()
    ttft = None
    last = None
    tokens = None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            payload = line[6:].strip()
            if payload == b'[DONE]':
                break
            event = json.loads(payload)
            if event.get('usage'):
                tokens = int(event['usage'].get('completion_tokens', 0))
            for choice in event.get('choices', []):
                if choice.get('text'):
                    now = time.time()
                    if ttft is None:
                        ttft = now - started
                    last = now
    return {'ttft': ttft, 'end': last - started if last else None,
            'tokens': tokens}


def one(url, model, prompt, timeout):
    try:
        return completion(url, model, prompt, timeout)
    except Exception as error:  # noqa: BLE001 - recorded, not raised
        return {'error': str(error)[:200]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('model')
    parser.add_argument('--reps', type=int, default=2)
    parser.add_argument('--tag', default='')
    parser.add_argument('--out')
    parser.add_argument('--corpus', default=DEFAULT_CORPUS)
    parser.add_argument('--timeout', type=float, default=900)
    args = parser.parse_args()

    text = open(os.path.expanduser(args.corpus)).read()
    chunks = [text[i * CHUNK_CHARS:(i + 1) * CHUNK_CHARS]
              for i in range((args.reps + 1) * 4)]
    if len(chunks) < (args.reps + 1) * 4 or not chunks[-1]:
        raise SystemExit('corpus is too short for the requested repetitions')

    results = {'tag': args.tag, 'url': args.url, 'model': args.model,
               'reps': args.reps, 'chunk_chars': CHUNK_CHARS,
               'max_tokens': MAX_TOKENS,
               'protocol': '4 disjoint prose windows per rep, 256 greedy tokens; '
                           'single = 4 sequential requests, 4-stream = 4 concurrent; '
                           'prompts never reused; warmup discarded',
               'runs': []}

    print(json.dumps({'tag': args.tag, 'warmup': one(
        args.url, args.model, chunks[0], args.timeout)}), flush=True)

    for rep in range(args.reps):
        base = (rep + 1) * 4
        prompts = chunks[base:base + 4]

        single = [one(args.url, args.model, prompt, args.timeout)
                  for prompt in prompts]
        decode = [(item['tokens'] - 1) / (item['end'] - item['ttft'])
                  for item in single
                  if item.get('tokens') and item.get('end')
                  and item.get('ttft') is not None
                  and item['end'] > item['ttft']]
        ttft = [item['ttft'] for item in single
                if item.get('ttft') is not None]
        row = {'rep': rep, 'mode': 'single', 'requests': single,
               'decode_all': decode,
               'decode_mean': statistics.mean(decode) if decode else None,
               'decode_median': statistics.median(decode) if decode else None,
               'ttft_mean': statistics.mean(ttft) if ttft else None}
        results['runs'].append(row)
        print(json.dumps({key: row[key] for key in (
            'rep', 'mode', 'decode_all', 'decode_mean', 'decode_median',
            'ttft_mean')}), flush=True)

        streamed = [None] * 4
        barrier = threading.Barrier(5)

        def worker(index):
            barrier.wait()
            streamed[index] = one(args.url, args.model, prompts[index],
                                  args.timeout)

        threads = [threading.Thread(target=worker, args=(index,))
                   for index in range(4)]
        for thread in threads:
            thread.start()
        barrier.wait()
        started = time.time()
        for thread in threads:
            thread.join()
        wall = time.time() - started

        per_stream = [(item['tokens'] - 1) / (item['end'] - item['ttft'])
                      for item in streamed
                      if item and item.get('tokens') and item.get('end')
                      and item.get('ttft') is not None
                      and item['end'] > item['ttft']]
        tokens = [item['tokens'] for item in streamed
                  if item and item.get('tokens')]
        ttft = [item['ttft'] for item in streamed
                if item and item.get('ttft') is not None]
        row = {'rep': rep, 'mode': '4-stream', 'requests': streamed,
               'per_stream': per_stream,
               'per_stream_median': statistics.median(per_stream)
               if per_stream else None,
               'aggregate': sum(tokens) / wall if tokens else None,
               'ttft_median': statistics.median(ttft) if ttft else None,
               'ttft_max': max(ttft) if ttft else None,
               'wall': wall, 'tokens': tokens,
               'errors': [item['error'] for item in streamed
                          if item and item.get('error')]}
        results['runs'].append(row)
        print(json.dumps({key: row[key] for key in (
            'rep', 'mode', 'per_stream', 'per_stream_median', 'aggregate',
            'ttft_median', 'ttft_max', 'tokens', 'errors')}), flush=True)

    if args.out:
        with open(args.out, 'w') as output:
            json.dump(results, output, indent=1)
        print('wrote ' + args.out, flush=True)


if __name__ == '__main__':
    main()
