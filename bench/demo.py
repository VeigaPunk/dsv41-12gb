#!/usr/bin/env python3
"""Probes against a live llama-server endpoint. Standard library only.

usage: demo.py KIND --out FILE [--url URL]      KIND: timeline | count | reuse | code | tool | vision
       demo.py report DIR                         table from the JSON files reproduce.sh wrote into DIR

Every probe uses greedy decoding with thinking off, records the arrival time of each streamed
chunk, and stores a pass/fail check next to the server's own token counts and timings.
"""
import argparse
import base64
import json
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path

MODEL = 'atomicchat-dsv41-iq2xxs-q3k'
NOTES = Path(__file__).with_name('notes.md')
TIDES = ('Explain in plain prose how ocean tides work: the pull of the Moon and the Sun, '
         'spring and neap tides, and why most coasts see two high tides a day.')
SAMPLE_CSV = ('1201, /usr/bin/python3, 812 MiB\n3310, llama-server, 11237 MiB\n'
              '2077, /usr/lib/firefox/firefox, 364 MiB\n4521, blender, 2048 MiB\n')
SAMPLE_TOP3 = [[3310, 'llama-server', 11237], [4521, 'blender', 2048], [1201, '/usr/bin/python3', 812]]


def stream(url, messages, max_tokens, tools=None, cache_prompt=False):
    payload = {'model': MODEL, 'messages': messages, 'max_tokens': max_tokens, 'temperature': 0.0,
               'top_k': 1, 'seed': 1, 'stream': True, 'stream_options': {'include_usage': True},
               'cache_prompt': cache_prompt, 'chat_template_kwargs': {'enable_thinking': False}}
    if tools:
        payload.update(tools=tools, tool_choice='auto')
    req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    events, usage, timings, text, call = [], {}, {}, [], {'name': None, 'arguments': ''}
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:') or line[5:].strip() == '[DONE]':
                continue
            event = json.loads(line[5:])
            usage = event.get('usage') or usage
            timings = event.get('timings') or timings
            for choice in event.get('choices', []):
                delta = choice.get('delta') or {}
                piece = delta.get('content') or ''
                if piece:
                    text.append(piece)
                for part in delta.get('tool_calls') or []:
                    fn = part.get('function') or {}
                    call['name'] = fn.get('name') or call['name']
                    call['arguments'] += fn.get('arguments') or ''
                    piece += fn.get('arguments') or ''
                if piece:
                    events.append({'t': round(time.monotonic() - start, 4), 'text': piece})
    return {'ttft_s': events[0]['t'] if events else None, 'total_s': round(time.monotonic() - start, 3),
            'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': usage.get('completion_tokens'),
            'decode_tps': timings.get('predicted_per_second'), 'prompt_n': timings.get('prompt_n'),
            'cache_n': timings.get('cache_n'), 'text': ''.join(text), 'tool_call': call, 'events': events}


def png_red_blue(width=256, height=128):
    row = b'\x00' + b'\xdc\x1e\x1e' * (width // 2) + b'\x1e\x3c\xdc' * (width // 2)

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(row * height)) + chunk(b'IEND', b''))


def fenced(text):
    if '```' not in text:
        return text
    body = text.split('```', 2)[1]
    return body.split('\n', 1)[1] if '\n' in body else body


def probe(kind, url):
    if kind == 'timeline':
        r = stream(url, [{'role': 'user', 'content': TIDES}], 170)
        r.update(prompt=TIDES, check={'pass': r['completion_tokens'] == 170, 'detail': '170 tokens generated'})
    elif kind == 'count':
        prompt = 'Count from 1 to 100 as digits separated by single spaces. Output only the numbers.'
        r = stream(url, [{'role': 'user', 'content': prompt}], 200)
        ok = r['text'].split()[:100] == [str(i) for i in range(1, 101)]
        r.update(prompt=prompt, check={'pass': ok, 'detail': '1..100 in order'})
    elif kind == 'reuse':
        system = 'Answer questions about the following benchmark notes in one or two sentences.\n\n' + NOTES.read_text()
        q1 = 'Which single change gave the largest decode speed-up, and by how much?'
        q2 = 'And which change cut the time from launch to ready?'
        first = stream(url, [{'role': 'system', 'content': system}, {'role': 'user', 'content': q1}], 90, cache_prompt=True)
        r = stream(url, [{'role': 'system', 'content': system}, {'role': 'user', 'content': q1},
                         {'role': 'assistant', 'content': first['text']}, {'role': 'user', 'content': q2}],
                   90, cache_prompt=True)
        first.pop('events')
        reused = (r['cache_n'] or 0) >= 0.9 * (first['prompt_tokens'] or 1)
        r.update(prompt=q2, first_turn=first,
                 check={'pass': reused, 'detail': f"{r['cache_n']} of {r['prompt_tokens']} prompt tokens reused"})
    elif kind == 'code':
        prompt = ('Write a Python function top_vram(csv_text, n=3) that takes the output of '
                  '`nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader` '
                  'and returns the n processes using the most memory as (pid, name, mib) tuples. Code only.')
        r = stream(url, [{'role': 'user', 'content': prompt}], 260)
        harness = (fenced(r['text']) + f'\nimport json\nprint(json.dumps([[int(p), str(n), int(m)] '
                   f'for p, n, m in top_vram({SAMPLE_CSV!r}, 3)]))\n')
        try:
            run = subprocess.run([sys.executable, '-I', '-c', harness], capture_output=True, text=True, timeout=20)
            got = json.loads(run.stdout) if run.returncode == 0 else run.stderr.strip()[-200:]
        except (subprocess.TimeoutExpired, ValueError) as err:
            got = repr(err)
        r.update(prompt=prompt, check={'pass': got == SAMPLE_TOP3, 'detail': f'ran on sample input, returned {got}'})
    elif kind == 'tool':
        tools = [{'type': 'function', 'function': {
            'name': 'search_files', 'description': 'Search files under a directory for a regular expression.',
            'parameters': {'type': 'object', 'properties': {
                'pattern': {'type': 'string', 'description': 'regular expression'},
                'path': {'type': 'string', 'description': 'directory to search'}},
                'required': ['pattern', 'path'], 'additionalProperties': False}}}]
        prompt = 'Use the search_files tool to find every TODO comment under /srv/app/src. Do not answer from memory.'
        r = stream(url, [{'role': 'user', 'content': prompt}], 120, tools=tools)
        try:
            call_args = json.loads(r['tool_call']['arguments'])
        except ValueError:
            call_args = None
        ok = (r['tool_call']['name'] == 'search_files' and isinstance(call_args, dict)
              and 'TODO' in str(call_args.get('pattern')) and call_args.get('path') == '/srv/app/src')
        r.update(prompt=prompt, check={'pass': ok, 'detail': f"{r['tool_call']['name']}({r['tool_call']['arguments']})"})
    else:
        prompt = 'What colour is the left half of this image, and what colour is the right half?'
        image = 'data:image/png;base64,' + base64.b64encode(png_red_blue()).decode()
        r = stream(url, [{'role': 'user', 'content': [{'type': 'text', 'text': prompt},
                                                      {'type': 'image_url', 'image_url': {'url': image}}]}], 60)
        low = r['text'].lower()
        ok = 'red' in low and 'blue' in low and low.index('red') < low.index('blue')
        r.update(prompt=prompt, check={'pass': ok, 'detail': r['text'].strip()[:120]})
    r.pop('tool_call', None)
    r['kind'] = kind
    return r


def report(directory):
    d = Path(directory)

    def load(name):
        p = d / f'{name}.json'
        return json.loads(p.read_text()) if p.exists() else None

    def cell(data, key, unit, digits=1):
        return '—' if not data or data.get(key) is None else f'{data[key]:.{digits}f} {unit}'

    rows = [('launch to ready', 'ready', 'seconds', 's'), ('first token, 39-token prompt, first request', 'timeline', 'ttft_s', 's'),
            ('170 tokens finished', 'timeline', 'total_s', 's'), ('decode rate, prose', 'timeline', 'decode_tps', 'tok/s'),
            ('decode rate, counting', 'count', 'decode_tps', 'tok/s')]
    lines = ['| measurement | before | after |', '| --- | --- | --- |']
    for title, name, key, unit in rows:
        lines.append(f"| {title} | {cell(load('before-' + name), key, unit)} | {cell(load('after-' + name), key, unit)} |")
    for title, pick in (('first question on the notes document, to first token', lambda r: r['first_turn']),
                        ('second question on the same document, to first token', lambda r: r)):
        cells = [cell(pick(r) if r else None, 'ttft_s', 's') for r in (load('before-reuse'), load('after-reuse'))]
        lines.append(f'| {title} | {cells[0]} | {cells[1]} |')
    lines += ['', '| check | result | detail |', '| --- | --- | --- |']
    for name in ('after-count', 'after-reuse', 'after-code', 'after-tool', 'after-vision'):
        r = load(name)
        if r:
            detail = r['check']['detail'].replace('|', '\\|').replace('\n', ' ')
            lines.append(f"| {r['kind']} | {'pass' if r['check']['pass'] else 'FAIL'} | {detail} |")
    eq = d / 'equivalence.txt'
    if eq.exists():
        lines += ['', '```', eq.read_text().strip(), '```']
    text = '\n'.join(lines) + '\n'
    (d / 'REPORT.md').write_text(text)
    print(text)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == 'report':
        return report(sys.argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['timeline', 'count', 'reuse', 'code', 'tool', 'vision'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--url', default='http://127.0.0.1:8089')
    args = ap.parse_args()
    r = probe(args.kind, args.url)
    Path(args.out).write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(f"{Path(args.out).stem}: first_token={r['ttft_s']}s total={r['total_s']}s tokens={r['completion_tokens']} "
          f"decode={r['decode_tps'] and round(r['decode_tps'], 2)} tok/s check={'pass' if r['check']['pass'] else 'FAIL'} "
          f"({r['check']['detail'][:110]})")


if __name__ == '__main__':
    main()
