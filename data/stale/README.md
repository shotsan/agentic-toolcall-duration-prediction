Not used. Kept for the record.

- cachegrind_v2.jsonl, native_perf_v2_contended.jsonl (Dec 13): earlier parallel run (deprecated/run_v2_parallel.py). Its Cachegrind instruction totals are about 1% of the native instruction counts for the same commands (median ratio 0.01), so the Cachegrind side is not usable; the native side ran next to Cachegrind workers and is marked contended.
- measure_v2_pilot1_quotingbug.jsonl (Dec 14 pilot): commands were passed to `bash -lc` with JSON quoting inside double quotes, which changes 1,648 of 6,394 commands (for example `$` expansion). Fixed with shlex.quote.
- eval_v2.* : analysis of the Dec 13 data.

Current data: data/measure_v2.jsonl from src/pipeline/measure_v2.py. In the fixed pilot, Cachegrind Ir / native user-mode instructions was 0.85 to 1.01 on all 12 commands.
