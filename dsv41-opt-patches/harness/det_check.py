#!/usr/bin/env python3
"""Greedy-decoding probe: same prompts, temperature 0, fixed seed, thinking off.

`run LABEL` stores the generated text and per-token top-5 logprobs for a live server.
`cmp A B` reports, per prompt, whether the texts are identical, the common token
prefix length, and the largest logprob difference on the shared prefix.
"""
import json
import sys
import urllib.request
from pathlib import Path

OUT = Path('/fast/scratch/dsv41-local-deploy/bench/equiv')
URL = 'http://127.0.0.1:8080/v1/chat/completions'
PROMPTS = [
    'List the first twelve prime numbers separated by commas, then stop.',
    'In two sentences, explain why the sky appears blue during the day.',
    'Write a Python function is_even(n) that returns True when n is even. Code only.',
]


def ask(prompt, max_tokens=64):
    payload = {
        'model': 'atomicchat-dsv41-iq2xxs-q3k',
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': max_tokens, 'temperature': 0.0, 'top_p': 1.0, 'top_k': 1, 'seed': 1,
        'stream': False, 'cache_prompt': False, 'logprobs': True, 'top_logprobs': 5,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        body = json.load(resp)
    choice = body['choices'][0]
    tokens = [{'token': t['token'], 'logprob': t['logprob'],
               'top': {a['token']: a['logprob'] for a in t.get('top_logprobs', [])}}
              for t in (choice.get('logprobs') or {}).get('content', [])]
    return {'prompt': prompt, 'text': choice['message'].get('content') or '', 'tokens': tokens,
            'timings': body.get('timings', {})}


def run(label):
    OUT.mkdir(parents=True, exist_ok=True)
    results = [ask(p) for p in PROMPTS]
    (OUT / f'{label}.json').write_text(json.dumps(results, ensure_ascii=False, indent=1))
    for r in results:
        print(f"DET {label} n_tok={len(r['tokens'])} text={r['text'][:70]!r}")


def cmp(a, b):
    ra = json.loads((OUT / f'{a}.json').read_text())
    rb = json.loads((OUT / f'{b}.json').read_text())
    all_same = True
    for i, (x, y) in enumerate(zip(ra, rb)):
        tx, ty = x['tokens'], y['tokens']
        prefix = 0
        while prefix < min(len(tx), len(ty)) and tx[prefix]['token'] == ty[prefix]['token']:
            prefix += 1
        diffs = [abs(tx[k]['logprob'] - ty[k]['logprob']) for k in range(prefix)]
        same = x['text'] == y['text']
        all_same &= same
        print(f"CMP {a} vs {b} prompt{i}: identical_text={same} tokens={len(tx)}/{len(ty)} "
              f"common_prefix={prefix} max_logprob_diff={max(diffs) if diffs else 0:.2e}")
    print(f"CMP {a} vs {b}: ALL_IDENTICAL={all_same}")


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2])
    else:
        cmp(sys.argv[2], sys.argv[3])
