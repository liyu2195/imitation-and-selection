# code benchmark scout 2 (Claude for Liang, 5 Dec 2026): same 1,000 pool problems as scout 1, with the fixed harness (sigrun.prepare:
# the block that defines the function, sanitized of load-time calls/asserts, after a standard import header). Greedy pass@1 of the
# four students; 8 samples (T 0.8, replies kept) of six teacher candidates. Outputs to <bucket>/acl_st/cot/code/scout2/.
cd $D; mkdir -p cb2 && cd cb2; R=scout2; O=$C/code/$R
gcloud storage ls $O/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q "$C/code/bench/*.py" . > /dev/null 2>&1
gcloud storage cp -q $C/code/scout1/pool.jsonl . > /dev/null 2>&1
[ -s pool.jsonl ] || { echo "no pool"; exit 1; }
for M in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct microsoft/Phi-4-mini-instruct Qwen/Qwen2.5-7B-Instruct; do
  timeout 3600 python code_scout.py sample --pool pool.jsonl --model $M --n 1 --temperature 0 --limit 1000 --out s_$(basename $M).jsonl 2>&1 | grep -v -i warn | tail -1
  gcloud storage cp -q s_$(basename $M).jsonl $O/ > /dev/null 2>&1
done
for M in Qwen/Qwen2.5-0.5B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct Qwen/Qwen2.5-Coder-0.5B-Instruct Qwen/Qwen2.5-Coder-1.5B-Instruct ibm-granite/granite-3.1-2b-instruct deepseek-ai/deepseek-coder-1.3b-instruct; do
  timeout 3600 python code_scout.py sample --pool pool.jsonl --model $M --n 8 --temperature 0.8 --limit 1000 --keep_code 1 --keep_text 1 --out t_$(basename $M).jsonl 2>&1 | grep -v -i warn | tail -1
  gcloud storage cp -q t_$(basename $M).jsonl $O/ > /dev/null 2>&1
done
echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN.done > /dev/null 2>&1
