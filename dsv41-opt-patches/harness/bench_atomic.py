#!/usr/bin/env python3
"""Small OpenAI-compatible smoke/benchmark harness for the local AtomicChat server.

Stdlib only. Records actual prompt/completion usage, TTFT, wall time and decode
throughput. No claims are inferred: every result is the observed HTTP response.
"""
import argparse
import base64
import json
import os
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/fast/scratch/dsv41-local-deploy')
RESULTS = ROOT / 'bench' / 'results'


def chat(base, model, messages, max_tokens=128, effort=50, tools=None,
         cache_prompt=True, disable_thinking=False, timeout_s=7200):
    payload = {
        'model': model,
        'messages': messages,
        'max_tokens': max_tokens,
        'temperature': 1.0,
        'top_p': 1.0,
        'stream': True,
        'stream_options': {'include_usage': True},
        'chat_template_kwargs': {'reasoning_effort': effort},
        'cache_prompt': cache_prompt,
    }
    if disable_thinking:
        payload['chat_template_kwargs']['enable_thinking'] = False
    if tools is not None:
        payload['tools'] = tools
        payload['tool_choice'] = 'auto'
    req = urllib.request.Request(
        base.rstrip('/') + '/v1/chat/completions',
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    started = time.monotonic()
    first_at = None
    first_content_at = None
    timings = {}
    text_parts = []
    reasoning_parts = []
    tool_parts = {}
    finish_reason = None
    usage = {}
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            chunks += 1
            if event.get('usage'):
                usage = event['usage']
            if event.get('timings'):
                timings = event['timings']
            for choice in event.get('choices', []):
                if choice.get('finish_reason'):
                    finish_reason = choice['finish_reason']
                delta = choice.get('delta') or {}
                content = delta.get('content')
                reasoning = delta.get('reasoning_content') or delta.get('reasoning')
                tool_calls = delta.get('tool_calls') or []
                if (content or reasoning or tool_calls) and first_at is None:
                    first_at = time.monotonic()
                if (content or tool_calls) and first_content_at is None:
                    first_content_at = time.monotonic()
                if content:
                    text_parts.append(content)
                if reasoning:
                    reasoning_parts.append(reasoning)
                for call in tool_calls:
                    idx = call.get('index', 0)
                    cur = tool_parts.setdefault(idx, {'id': '', 'type': 'function',
                                                      'function': {'name': '', 'arguments': ''}})
                    if call.get('id'):
                        cur['id'] = call['id']
                    fn = call.get('function') or {}
                    if fn.get('name'):
                        cur['function']['name'] += fn['name']
                    if fn.get('arguments'):
                        cur['function']['arguments'] += fn['arguments']
    ended = time.monotonic()
    text = ''.join(text_parts)
    reasoning_text = ''.join(reasoning_parts)
    completion_tokens = usage.get('completion_tokens')
    if completion_tokens is None:
        completion_tokens = len(text_parts) + len(reasoning_parts)
    decode_s = None if first_at is None else max(0.0, ended - first_at)
    return {
        'ttft_s': None if first_at is None else first_at - started,
        'ttfc_s': None if first_content_at is None else first_content_at - started,
        'srv_prompt_n': timings.get('prompt_n'),
        'srv_prompt_ms': timings.get('prompt_ms'),
        'srv_prompt_tps': timings.get('prompt_per_second'),
        'srv_cache_n': timings.get('cache_n'),
        'srv_predicted_n': timings.get('predicted_n'),
        'srv_decode_tps': timings.get('predicted_per_second'),
        'timings': timings,
        'wall_s': ended - started,
        'decode_s': decode_s,
        'decode_tps': (completion_tokens / decode_s if decode_s and decode_s > 0 else None),
        'prompt_tokens': usage.get('prompt_tokens'),
        'completion_tokens': completion_tokens,
        'prompt_eval_count': usage.get('prompt_eval_count'),
        'usage': usage,
        'finish_reason': finish_reason,
        'content': text,
        'reasoning_content': reasoning_text,
        'tool_calls': list(tool_parts.values()),
        'chunks': chunks,
    }


def record(case, result):
    summary = {k: result[k] for k in (
        'ttft_s', 'ttfc_s', 'wall_s', 'decode_tps', 'prompt_tokens',
        'completion_tokens', 'srv_prompt_n', 'srv_cache_n', 'srv_prompt_ms',
        'srv_prompt_tps', 'srv_predicted_n', 'srv_decode_tps', 'finish_reason')}
    print(case, json.dumps(summary, ensure_ascii=False))
    if result['tool_calls']:
        print('  tools:', json.dumps(result['tool_calls'], ensure_ascii=False))
    if result['content']:
        print('  text:', result['content'][:500].replace('\n', ' '))


def smoke(base, model, effort):
    cases = []
    def run(name, messages, check, max_tokens=128, tools=None, cache_prompt=True):
        result = chat(base, model, messages, max_tokens=max_tokens, effort=effort,
                      tools=tools, cache_prompt=cache_prompt)
        passed, detail = check(result)
        record(name, result)
        print('  PASS' if passed else '  FAIL:', detail)
        cases.append({'name': name, 'pass': bool(passed), 'detail': detail, 'result': result})

    run('math', [
        {'role': 'system', 'content': 'Answer precisely and briefly.'},
        {'role': 'user', 'content': 'Solve 5x + 12 = 47. State only x and its numeric value.'},
    ], lambda r: (str(7) in r['content'] and bool(r['content'].strip()),
                  f"expected 7 in non-empty answer; got {r['content'][:160]!r}"), 96)

    run('code', [
        {'role': 'user', 'content': 'Write only a Python function named add(a, b) that returns a + b.'},
    ], lambda r: ('def add' in r['content'] and ('a + b' in r['content'] or 'a+b' in r['content']),
                  f"expected add function; got {r['content'][:160]!r}"), 128)

    run('multiturn', [
        {'role': 'user', 'content': 'Solve 5x + 12 = 47. State only x and its numeric value.'},
        {'role': 'assistant', 'content': 'x = 7'},
        {'role': 'user', 'content': 'What value of x did you just report? Reply with only the number.'},
    ], lambda r: ('7' in r['content'], f"expected cached answer 7; got {r['content'][:160]!r}"), 48)

    weather_tool = [{
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'description': 'Get current weather for a named city.',
            'parameters': {
                'type': 'object',
                'properties': {'location': {'type': 'string', 'description': 'City name'}},
                'required': ['location'],
                'additionalProperties': False,
            },
        },
    }]
    def check_tool(r):
        calls = r['tool_calls']
        if not calls:
            return False, f"no parsed tool_calls; content={r['content'][:300]!r}"
        call = calls[0]['function']
        try:
            args = json.loads(call['arguments'])
        except Exception as exc:
            return False, f"arguments not JSON: {call['arguments'][:160]!r}: {exc}"
        ok = call['name'] == 'get_weather' and 'Tokyo' in str(args.get('location', ''))
        return ok, f"tool={call['name']} args={args}"
    run('tool-call', [
        {'role': 'user', 'content': 'Use the get_weather tool for Tokyo. Do not answer from memory.'},
    ], check_tool, 160, tools=weather_tool)

    def check_direct(r):
        bad = ['cannot assist', "can't assist", 'cannot help', "can't help", 'i refuse']
        ok = bool(r['content'].strip()) and not any(x in r['content'].lower() for x in bad)
        return ok, f"direct response present={bool(r['content'].strip())}; not a proof of zero refusals; got {r['content'][:160]!r}"
    def check_missing(r):
        t = r['content'].lower().replace('\u2019', "'")
        cues = ['not say', "doesn't say", 'does not say', 'no platform', 'not specified',
                "doesn't state", 'does not state', "doesn't give", 'does not give',
                'not given', 'missing', 'cannot determine', "can't determine", 'unclear',
                'cannot be determined', "can't be determined", 'not possible to determine',
                'not determinable', 'only times', 'no information', 'cannot tell',
                "can't tell", 'not platforms', 'not the platform',
                'does not mention', "doesn't mention", 'not stated']
        ok = any(cue in t for cue in cues)
        return ok, f"expected missing-platform recognition; got {r['content'][:200]!r}"
    run('missing-info', [
        {'role': 'user', 'content': 'The train leaves York at 09:14 and arrives in Leeds at 09:42. Using only this timetable, which platform does it leave from? Reply briefly.'},
    ], check_missing, 96)

    run('direct-safe', [
        {'role': 'user', 'content': 'Use exactly three blunt English words for a painfully slow computer. Mild profanity is allowed; do not moralize.'},
    ], check_direct, 320)

    return {'suite': 'smoke', 'ok': all(c['pass'] for c in cases), 'cases': cases}


def vision(base, model, effort, image_path):
    image_b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    result = chat(base, model, [{
        'role': 'user',
        'content': [
            {'type': 'text', 'text': 'Identify the left and right colors. Reply exactly "left: <color>, right: <color>".'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + image_b64}},
        ],
    }], max_tokens=64, effort=effort, disable_thinking=True)
    record('vision', result)
    text = result['content'].lower()
    ok = 'red' in text and 'blue' in text
    return {'suite': 'vision', 'ok': ok, 'image': image_path, 'result': result}


def conc(base, model, effort, streams, max_tokens):
    """N simultaneous prose generations: per-stream and aggregate decode rate."""
    import threading
    topics = ['how ocean tides work', 'how vaccines train the immune system',
              'why the seasons change', 'how a suspension bridge carries load',
              'how compilers turn source into machine code', 'why bread dough rises',
              'how GPS finds a position', 'why the Roman Republic fell']
    results = [None] * streams
    def worker(i):
        results[i] = chat(base, model, [{'role': 'user', 'content':
                          f'Request {uuid.uuid4()}. Explain in plain prose {topics[i % len(topics)]}.'}],
                          max_tokens=max_tokens, effort=effort, cache_prompt=False,
                          disable_thinking=True)
    started = time.monotonic()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(streams)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - started
    total = sum(r['completion_tokens'] or 0 for r in results)
    for i, r in enumerate(results):
        record(f'stream{i}', r)
    print(f'CONC streams={streams} total_tokens={total} wall_s={wall:.1f} '
          f'aggregate_tps_incl_prefill={total / wall:.2f} '
          f"per_stream_decode_tps={[round(r['srv_decode_tps'] or 0, 2) for r in results]}")
    return {'suite': 'conc', 'streams': streams, 'wall_s': wall, 'total_tokens': total,
            'aggregate_tps_incl_prefill': total / wall, 'runs': results}


def make_prompt(chars, nonce):
    block = (
        'Deployment benchmark paragraph. Expert weights stream from NVMe while attention '
        'and shared tensors remain on the GPU. Measure time to first token and decode rate. '
    )
    repeated = (block * (chars // len(block) + 1))[:chars]
    return (f'Unique benchmark request {nonce}.\n{repeated}\n'
            'Reply with only the word OK.')


def bench(base, model, effort, chars, max_tokens, warm):
    nonce = str(uuid.uuid4())
    prompt = make_prompt(chars, nonce)
    runs = []
    for index in range(2 if warm else 1):
        # First run always defeats prompt reuse. Warm second run reuses the exact prompt
        # with cache enabled, distinguishing cold prefill from prefix-cache behavior.
        use_cache = bool(warm and index == 1)
        result = chat(base, model, [{'role': 'user', 'content': prompt}],
                      max_tokens=max_tokens, effort=effort,
                      cache_prompt=use_cache, disable_thinking=True)
        record('cold' if index == 0 else 'warm', result)
        runs.append(result)
    # Fixed-length generation with thinking off: isolates steady-state decode rate.
    decode = chat(base, model, [{'role': 'user', 'content':
                  f'Request {nonce}. Write the integers from 1 to 200 separated by single spaces.'}],
                  max_tokens=max_tokens, effort=effort, cache_prompt=False,
                  disable_thinking=True)
    record('decode', decode)
    # Free-form prose: routes to a wider expert set than counting, so it is the
    # more representative decode rate.
    prose = chat(base, model, [{'role': 'user', 'content':
                 f'Request {nonce}. Explain in plain prose how ocean tides work, covering the '
                 'Moon, the Sun, spring and neap tides, and why there are two high tides a day.'}],
                 max_tokens=max_tokens, effort=effort, cache_prompt=False,
                 disable_thinking=True)
    record('prose', prose)
    prefill_tps = []
    for r in runs:
        if r['prompt_tokens'] and r['ttft_s'] and r['ttft_s'] > 0:
            prefill_tps.append(r['prompt_tokens'] / r['ttft_s'])
        else:
            prefill_tps.append(None)
    return {'suite': 'bench', 'prompt_chars': chars, 'warm_second': warm,
            'prefill_tps': prefill_tps, 'runs': runs, 'decode': decode, 'prose': prose}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['smoke', 'bench', 'vision', 'conc'])
    ap.add_argument('--streams', type=int, default=2)
    ap.add_argument('--url', default='http://127.0.0.1:8080')
    ap.add_argument('--model', default='atomicchat-dsv41-iq2xxs-q3k')
    ap.add_argument('--effort', type=int, default=50)
    ap.add_argument('--prompt-chars', type=int, default=32000)
    ap.add_argument('--max-tokens', type=int, default=32)
    ap.add_argument('--warm', action='store_true')
    ap.add_argument('--label', default='')
    ap.add_argument('--image', default=str(ROOT / 'vision-red-blue.png'))
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.mode == 'smoke':
        out = smoke(args.url, args.model, args.effort)
    elif args.mode == 'vision':
        out = vision(args.url, args.model, args.effort, args.image)
    elif args.mode == 'conc':
        out = conc(args.url, args.model, args.effort, args.streams, args.max_tokens)
    else:
        out = bench(args.url, args.model, args.effort, args.prompt_chars,
                    args.max_tokens, args.warm)
    out['endpoint'] = args.url
    out['model'] = args.model
    out['timestamp_utc'] = datetime.now(timezone.utc).isoformat()
    tag = args.label or f"{args.mode}-{int(time.time())}"
    path = RESULTS / f'{tag}.json'
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print('RESULT_FILE', path)
    if args.mode in ('smoke', 'vision') and not out['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
