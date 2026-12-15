#!/usr/bin/env python3
"""Greedy-decoding probe: same prompts, temperature 0, fixed seed, thinking off.

`run URL FILE` stores the generated text and per-token top-5 logprobs of a live server.
`cmp A B` reports, per prompt, whether the texts are identical, the common token prefix
length, and the largest logprob difference on the shared prefix; exits 1 unless all are identical.
"""
import json
import sys
import urllib.request
from pathlib import Path

PROMPTS = [
    'List the first twelve prime numbers separated by commas, then stop.',
    'In two sentences, explain why the sky appears blue during the day.',
    'Write a Python function is_even(n) that returns True when n is even. Code only.',
]


def ask(url, prompt, max_tokens=64):
    payload = {
        'model': 'atomicchat-dsv41-iq2xxs-q3k',
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': max_tokens, 'temperature': 0.0, 'top_p': 1.0, 'top_k': 1, 'seed': 1,
        'stream': False, 'cache_prompt': False, 'logprobs': True, 'top_logprobs': 5,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        choice = json.load(resp)['choices'][0]
    tokens = [{'token': t['token'], 'logprob': t['logprob'],
               'top': {a['token']: a['logprob'] for a in t.get('top_logprobs', [])}}
              for t in (choice.get('logprobs') or {}).get('content', [])]
    return {'prompt': prompt, 'text': choice['message'].get('content') or '', 'tokens': tokens}


def run(url, out):
    results = [ask(url, p) for p in PROMPTS]
    Path(out).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    for r in results:
        print(f"{Path(out).stem}: {len(r['tokens'])} tokens, text={r['text'][:60]!r}")


def cmp(a, b):
    ra, rb = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    all_same = True
    for i, (x, y) in enumerate(zip(ra, rb)):
        tx, ty = x['tokens'], y['tokens']
        prefix = 0
        while prefix < min(len(tx), len(ty)) and tx[prefix]['token'] == ty[prefix]['token']:
            prefix += 1
        diff = max((abs(tx[k]['logprob'] - ty[k]['logprob']) for k in range(prefix)), default=0)
        top_same = all(tx[k]['top'] == ty[k]['top'] for k in range(prefix))
        same = x['text'] == y['text'] and len(tx) == len(ty) == prefix and diff == 0 and top_same
        all_same &= same
        print(f"prompt {i}: identical_text={x['text'] == y['text']} tokens={len(tx)}/{len(ty)} "
              f"common_prefix={prefix} max_logprob_diff={diff:.2e} top5_identical={top_same}")
    print(f"{Path(a).stem} vs {Path(b).stem}: BIT_IDENTICAL={all_same}")
    return 0 if all_same else 1


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'run':
        run(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == 'cmp':
        sys.exit(cmp(sys.argv[2], sys.argv[3]))
    else:
        sys.exit(__doc__)
