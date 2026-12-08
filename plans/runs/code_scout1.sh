# Build the reference-signature pool used by the code sibling and teacher-screening plans.
cd $D; mkdir -p cb && cd cb; R=scout1; O=$C/code/$R
gcloud storage ls $O/pool.jsonl > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q "$C/code/bench/*" . > /dev/null 2>&1
timeout 3000 python code_scout.py ref --cand pool_candidates.jsonl --out pool.jsonl 2>&1 | tail -2
gcloud storage cp -q pool.jsonl $O/ > /dev/null 2>&1
