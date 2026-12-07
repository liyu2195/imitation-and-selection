# code benchmark siblings, shard 1/2 (Claude for Liang, 5 Dec 2026): versions written by Llama-3.1-8B-Instruct (bucket copy) and
# checked by DeepSeek-Coder-6.7B-Instruct (code_bench/code_sib.py). Outputs to <bucket>/acl_st/cot/code/sib/.
cd $D; mkdir -p cbs && cd cbs; O=$C/code/sib
gcloud storage ls $O/RUN_1.done > /dev/null 2>&1 && { echo "shard 1 already done"; exit 0; }
gcloud storage cp -q "$C/code/bench/*.py" . > /dev/null 2>&1
gcloud storage cp -q $C/code/scout1/pool.jsonl . > /dev/null 2>&1
mkdir -p $D/models; [ -s $D/models/Llama-3.1-8B-Instruct/config.json ] || gcloud storage cp -q -r $GS/models/meta-llama/Llama-3.1-8B-Instruct $D/models/ > /dev/null 2>&1
[ -s pool.jsonl ] && [ -s $D/models/Llama-3.1-8B-Instruct/config.json ] || { echo "inputs missing"; exit 1; }
if ! gcloud storage ls $O/cand_1.jsonl > /dev/null 2>&1; then
  timeout 9000 python code_sib.py write --pool pool.jsonl --model $D/models/Llama-3.1-8B-Instruct --k 3 --shard 1/2 --out cand_1.jsonl 2>&1 | grep -v -i warn | tail -2
  gcloud storage cp -q cand_1.jsonl $O/ > /dev/null 2>&1
else gcloud storage cp -q $O/cand_1.jsonl . > /dev/null 2>&1; fi
timeout 12000 python code_sib.py check --cands cand_1.jsonl --model deepseek-ai/deepseek-coder-6.7b-instruct --n 4 --out sib_1.jsonl 2>&1 | grep -v -i warn | tail -2
gcloud storage cp -q sib_1.jsonl $O/ > /dev/null 2>&1
[ -s sib_1.jsonl ] && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN_1.done > /dev/null 2>&1
