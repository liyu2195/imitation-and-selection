# E7 checker (Claude for Liang Yue, 13 Dec 2026): exactly E1's checker on draw 3.
# openai/gpt-oss-120b on four A100s (tensor parallel 4), medium effort, temperature 1.0, top_p 1.0, 16,384-token cap, final channel only.
# Stage 1: 2 samples on every problem (seed 0); F = no sample equals the key and at least one is readable; A = both samples equal the
# key. Stage 2: 4 samples on F (seed 1).
set -e
L=gs://YOUR_BUCKET/cot/wild/e7/live
python wild_gen.py verify --data e7_sub.jsonl --n 2 --seed 0 --model openai/gpt-oss-120b --tp 4 --effort medium --cap 16384 --max_len 20480 --gpu_mem 0.90 --out v1.jsonl --upload $L
python wild_gen.py flag --data e7_sub.jsonl --verify v1.jsonl --out_flag F.json --out_agree A.json
gcloud storage cp -q F.json A.json F_stats.json $L/ > /dev/null 2>&1 || true
python wild_gen.py verify --data e7_sub.jsonl --only F.json --n 4 --seed 1 --model openai/gpt-oss-120b --tp 4 --effort medium --cap 16384 --max_len 20480 --gpu_mem 0.90 --out v2.jsonl --upload $L
