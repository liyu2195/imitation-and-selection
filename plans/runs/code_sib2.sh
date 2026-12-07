# code benchmark siblings, second pass (Claude for Liang, 5 Dec 2026): easy + medium pool (5,764 problems), 4 more versions per problem
# (seed 1, temperature 0.9, ids tagged "b"), same writer and checker as pass 1. Outputs to <bucket>/acl_st/cot/code/sib/.
cd $D; mkdir -p cbs2 && cd cbs2; O=$C/code/sib
gcloud storage ls $O/RUN_p2.done > /dev/null 2>&1 && { echo "pass 2 already done"; exit 0; }
gcloud storage cp -q "$C/code/bench/*.py" . > /dev/null 2>&1; gcloud storage cp -q $C/code/pool_em.jsonl . > /dev/null 2>&1
mkdir -p $D/models; [ -s $D/models/Llama-3.1-8B-Instruct/config.json ] || gcloud storage cp -q -r $GS/models/meta-llama/Llama-3.1-8B-Instruct $D/models/ > /dev/null 2>&1
[ -s pool_em.jsonl ] && [ -s $D/models/Llama-3.1-8B-Instruct/config.json ] || { echo "inputs missing"; exit 1; }
if ! gcloud storage ls $O/cand_p2.jsonl > /dev/null 2>&1; then
  timeout 12000 python code_sib.py write --pool pool_em.jsonl --model $D/models/Llama-3.1-8B-Instruct --k 4 --seed 1 --temp 0.9 --tag b --out cand_p2.jsonl 2>&1 | grep -v -i warn | tail -2
  [ -s cand_p2.jsonl ] && gcloud storage cp -q cand_p2.jsonl $O/ > /dev/null 2>&1
else gcloud storage cp -q $O/cand_p2.jsonl . > /dev/null 2>&1; fi
[ -s cand_p2.jsonl ] || { echo "no candidates"; exit 1; }
timeout 12000 python code_sib.py check --cands cand_p2.jsonl --model deepseek-ai/deepseek-coder-6.7b-instruct --n 4 --out sib_p2.jsonl 2>&1 | grep -v -i warn | tail -2
[ -s sib_p2.jsonl ] && gcloud storage cp -q sib_p2.jsonl $O/ > /dev/null 2>&1 && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN_p2.done > /dev/null 2>&1
