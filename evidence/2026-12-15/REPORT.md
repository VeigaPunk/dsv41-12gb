| measurement | before | after |
| --- | --- | --- |
| launch to ready | 25.2 s | 3.6 s |
| first token, 39-token prompt, first request | 11.0 s | 6.5 s |
| 170 tokens finished | 65.6 s | 23.7 s |
| decode rate, prose | 3.1 tok/s | 9.8 tok/s |
| decode rate, counting | 3.0 tok/s | 16.5 tok/s |
| first question on the notes document, to first token | 52.7 s | 78.0 s |
| second question on the same document, to first token | 7.6 s | 2.1 s |

| check | result | detail |
| --- | --- | --- |
| count | pass | 1..100 in order |
| reuse | pass | 1811 of 1826 prompt tokens reused |
| code | pass | ran on sample input, returned [[3310, 'llama-server', 11237], [4521, 'blender', 2048], [1201, '/usr/bin/python3', 812]] |
| tool | pass | search_files({"pattern":"TODO","path":"/srv/app/src"}) |
| vision | pass | The left half of the image is red, and the right half is blue. |

```
prompt 0: identical_text=True tokens=35/35 common_prefix=35 max_logprob_diff=0.00e+00 top5_identical=True
prompt 1: identical_text=True tokens=64/64 common_prefix=64 max_logprob_diff=0.00e+00 top5_identical=True
prompt 2: identical_text=True tokens=21/21 common_prefix=21 max_logprob_diff=0.00e+00 top5_identical=True
eq-unpatched vs eq-patched-off: BIT_IDENTICAL=True
```
