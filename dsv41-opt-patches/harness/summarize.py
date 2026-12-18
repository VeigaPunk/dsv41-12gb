#!/usr/bin/env python3
"""Print one row per tuning label from bench/results/<label>.json + after-snapshot."""
import json, re, sys
from pathlib import Path
R = Path('/fast/scratch/dsv41-local-deploy/bench')
print(f"{'label':20} {'ptok':>5} {'cold_s':>7} {'warm_s':>7} {'warm_cache':>10} {'d_ttft':>6} {'dec_tps':>7} {'prose_tps':>9} {'vram_used':>9} {'vram_free':>9} {'rss_GiB':>7} {'swap_GiB':>8}")
for label in sys.argv[1:]:
    p = R / 'results' / f'{label}.json'
    if not p.exists():
        print(f'{label:20} (no result)'); continue
    d = json.loads(p.read_text()); runs = d['runs']; dec = d.get('decode') or {}
    prose = d.get('prose') or {}
    a = (R / 'tuning' / f'{label}-after.log')
    t = a.read_text() if a.exists() else ''
    g = re.search(r'RTX 5070, (\d+) MiB, (\d+) MiB', t)
    rss = re.search(r'VmRSS:\s+(\d+)', t); sw = re.search(r'Swap:\s+\d+\s+(\d+)', t)
    f = lambda v, n=1: '-' if v is None else f'{v:.{n}f}'
    warm = runs[1] if len(runs) > 1 else {}
    print(f"{label:20} {runs[0].get('prompt_tokens') or 0:>5} {f(runs[0].get('ttft_s')):>7} {f(warm.get('ttft_s')):>7} {str(warm.get('srv_cache_n')):>10} {f(dec.get('ttft_s')):>6} {f(dec.get('srv_decode_tps'),2):>7} {f(prose.get('srv_decode_tps'),2):>9} {g.group(1) if g else '-':>9} {g.group(2) if g else '-':>9} {f(int(rss.group(1))/1048576 if rss else None):>7} {f(int(sw.group(1))/2**30 if sw else None,2):>8}")
