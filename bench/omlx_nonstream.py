#!/usr/bin/env python3
"""Non-streaming variant for servers that buffer SSE text to the end.

oMLX returns the whole completion in the final SSE event, so the streaming
client cannot separate prefill from decode. Its OpenAI response carries
`usage.time_to_first_token`, `usage.total_time` and
`usage.generation_tokens_per_second`; this script reads those fields for four
sequential prompts and then the same four concurrently.

Example:
  python3 bench/omlx_nonstream.py http://127.0.0.1:8095 inkling-2-mini-oq4e \
      --out bench/results/2026-11-28-4bit-omlx-nonstream.json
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


def one(url, model, prompt, timeout):
    body = json.dumps({'model': model, 'prompt': prompt,
                       'max_tokens': MAX_TOKENS, 'temperature': 0,
                       'stream': False}).encode()
    request = urllib.request.Request(
        url + '/v1/completions', data=body,
        headers={'Content-Type': 'application/json'})
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    usage = payload.get('usage') or {}
    return {'wall': time.time() - started,
            'tokens': usage.get('completion_tokens'),
            'ttft': usage.get('time_to_first_token'),
            'total': usage.get('total_time'),
            'generation_s': usage.get('generation_duration'),
            'decode': usage.get('generation_tokens_per_second'),
            'text': payload['choices'][0]['text'][:40]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('model')
    parser.add_argument('--reps', type=int, default=1)
    parser.add_argument('--out')
    parser.add_argument('--corpus', default=DEFAULT_CORPUS)
    parser.add_argument('--timeout', type=float, default=900)
    args = parser.parse_args()

    text = open(os.path.expanduser(args.corpus)).read()
    chunks = [text[i * CHUNK_CHARS:(i + 1) * CHUNK_CHARS]
              for i in range((args.reps + 1) * 4)]

    print(json.dumps({'warmup': one(
        args.url, args.model, chunks[0], args.timeout)}), flush=True)

    results = []
    for rep in range(args.reps):
        base = (rep + 1) * 4
        prompts = chunks[base:base + 4]
        singles = [one(args.url, args.model, prompt, args.timeout)
                   for prompt in prompts]
        decode = [item['decode'] for item in singles if item.get('decode')]
        print(json.dumps({'rep': rep, 'mode': 'single', 'runs': singles,
                          'decode_median': statistics.median(decode)
                          if decode else None}), flush=True)

        out = [None] * 4
        barrier = threading.Barrier(5)

        def worker(index):
            barrier.wait()
            out[index] = one(args.url, args.model, prompts[index],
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
        tokens = sum(item['tokens'] for item in out if item.get('tokens'))
        per_stream = [item['decode'] for item in out if item.get('decode')]
        row = {'rep': rep, 'mode': '4-stream', 'runs': out,
               'aggregate': tokens / wall if tokens else None,
               'per_stream_median': statistics.median(per_stream)
               if per_stream else None,
               'wall': wall, 'tokens': tokens}
        results.append(row)
        print(json.dumps(row), flush=True)

    if args.out:
        with open(args.out, 'w') as output:
            json.dump(results, output, indent=1)
        print('wrote ' + args.out, flush=True)


if __name__ == '__main__':
    main()
