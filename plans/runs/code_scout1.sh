# code benchmark scout 1 (Claude for Liang, 5 Dec 2026): reference signatures -> pool; greedy pass@1 of the four students and 8-sample
# behaviour of four teacher candidates on the first 1,000 pool problems. Outputs to <bucket>/acl_st/cot/code/scout1/.
cd $D; mkdir -p cb && cd cb; R=scout1; O=$C/code/$R
gcloud storage ls $O/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q "$C/code/bench/*" . > /dev/null 2>&1
timeout 3000 python code_scout.py ref --cand pool_candidates.jsonl --out pool.jsonl 2>&1 | tail -2
gcloud storage cp -q pool.jsonl $O/ > /dev/null 2>&1
for M in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct microsoft/Phi-4-mini-instruct Qwen/Qwen2.5-7B-Instruct; do
  timeout 3600 python code_scout.py sample --pool pool.jsonl --model $M --n 1 --temperature 0 --limit 1000 --out s_$(basename $M).jsonl 2>&1 | grep -v -i warn | tail -1
  gcloud storage cp -q s_$(basename $M).jsonl $O/ > /dev/null 2>&1
done
for M in Qwen/Qwen2.5-0.5B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct Qwen/Qwen2.5-Coder-0.5B-Instruct Qwen/Qwen2.5-Coder-1.5B-Instruct; do
  timeout 3600 python code_scout.py sample --pool pool.jsonl --model $M --n 8 --temperature 0.8 --limit 1000 --keep_code 1 --out t_$(basename $M).jsonl 2>&1 | grep -v -i warn | tail -1
  gcloud storage cp -q t_$(basename $M).jsonl $O/ > /dev/null 2>&1
done
echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN.done > /dev/null 2>&1
