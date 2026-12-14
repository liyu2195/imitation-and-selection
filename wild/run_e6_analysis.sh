#!/bin/bash
# Fetch E6 outputs and run the analyses (Claude for Liang Yue, 13 Dec 2026). Run from wild/.
set -e
unset CLOUDSDK_AUTH_ACCESS_TOKEN; Q=gs://YOUR_BUCKET/cot/wild/e6
mkdir -p e6out
timeout 200 gcloud storage cat $Q/e6_counts.jsonl > e6out/e6_counts.jsonl
timeout 200 gcloud storage cat $Q/e6_dapo_overlap.json > e6out/e6_dapo_overlap.json
timeout 300 gcloud storage cat "$Q/s_e6_*.jsonl" > letters/ans_e6.jsonl
wc -l e6out/e6_counts.jsonl letters/ans_e6.jsonl
python3 -I e6_analyze.py --e1 e1 --e6 e6out/e6_counts.jsonl --dapo e6out/e6_dapo_overlap.json --out e6out/e6_results.json > e6out/e6_analyze.log 2>&1
python3 -I e6_mc_split.py --e1 e1 --e6 e6out/e6_counts.jsonl --dapo e6out/e6_dapo_overlap.json --out e6out/e6_mc_split.json > e6out/e6_mc_split.log 2>&1
python3 -I letters_analyze.py --draw e1 --e6counts e6out/e6_counts.jsonl --e6ans letters/ans_e6.jsonl --dapo e6out/e6_dapo_overlap.json --out e6out/e6_letters.json > e6out/e6_letters.log 2>&1
echo done
