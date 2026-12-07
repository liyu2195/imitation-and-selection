# code benchmark siblings, third pass (Claude for Liang, 5 Dec 2026): 12 more versions for each crossover parent (the 1,791 problems whose
# label is wrong for either teacher; pool_wrong.jsonl), seed 2, T 0.9, ids tagged "c"; same writer (Llama-3.1-8B-Instruct) and checker
# (DeepSeek-Coder-6.7B, majority of 4) as passes 1-2. Then both teachers' 8 samples and every student's greedy answer on the new siblings.
# Outputs: <bucket>/acl_st/cot/code/sib/ (cand_p3, sib_p3) and code/labels2/ (t8_sib_p3_*, g1_sib_p3_*).
cd $D; mkdir -p cbs3 && cd cbs3; O=$C/code/sib; L=$C/code/labels2
gcloud storage ls $O/RUN_p3.done > /dev/null 2>&1 && { echo "pass 3 already done"; exit 0; }
gcloud storage cp -q "$C/code/bench/*.py" . > /dev/null 2>&1; gcloud storage cp -q $C/code/pool_wrong.jsonl . > /dev/null 2>&1
mkdir -p $D/models; [ -s $D/models/Llama-3.1-8B-Instruct/config.json ] || gcloud storage cp -q -r $GS/models/meta-llama/Llama-3.1-8B-Instruct $D/models/ > /dev/null 2>&1
[ -s pool_wrong.jsonl ] && [ -s $D/models/Llama-3.1-8B-Instruct/config.json ] || { echo "inputs missing"; exit 1; }
if ! gcloud storage ls $O/cand_p3.jsonl > /dev/null 2>&1; then
  timeout 12000 python code_sib.py write --pool pool_wrong.jsonl --model $D/models/Llama-3.1-8B-Instruct --k 12 --seed 2 --temp 0.9 --tag c --out cand_p3.jsonl 2>&1 | grep -v -i warn | tail -2
  [ -s cand_p3.jsonl ] && gcloud storage cp -q cand_p3.jsonl $O/ > /dev/null 2>&1
else gcloud storage cp -q $O/cand_p3.jsonl . > /dev/null 2>&1; fi
[ -s cand_p3.jsonl ] || { echo "no candidates"; exit 1; }
if ! gcloud storage ls $O/sib_p3.jsonl > /dev/null 2>&1; then
  timeout 12000 python code_sib.py check --cands cand_p3.jsonl --model deepseek-ai/deepseek-coder-6.7b-instruct --n 4 --out sib_p3.jsonl 2>&1 | grep -v -i warn | tail -2
  [ -s sib_p3.jsonl ] && gcloud storage cp -q sib_p3.jsonl $O/ > /dev/null 2>&1
else gcloud storage cp -q $O/sib_p3.jsonl . > /dev/null 2>&1; fi
[ -s sib_p3.jsonl ] || { echo "no checked siblings"; exit 1; }
ok=1
for M in Qwen/Qwen2.5-0.5B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct; do
  f=t8_sib_p3_$(basename $M).jsonl; gcloud storage ls $L/$f > /dev/null 2>&1 && continue
  timeout 7200 python code_scout.py sample --pool sib_p3.jsonl --model $M --n 8 --temperature 0.8 --keep_code 1 --keep_text 1 --chunk 1000 --out $f 2>&1 | grep -v -i warn | tail -1
  [ -s $f ] && gcloud storage cp -q $f $L/ > /dev/null 2>&1 || ok=0
done
for M in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct microsoft/Phi-4-mini-instruct Qwen/Qwen2.5-7B-Instruct; do
  f=g1_sib_p3_$(basename $M).jsonl; gcloud storage ls $L/$f > /dev/null 2>&1 && continue
  timeout 7200 python code_scout.py sample --pool sib_p3.jsonl --model $M --n 1 --temperature 0 --chunk 1000 --out $f 2>&1 | grep -v -i warn | tail -1
  [ -s $f ] && gcloud storage cp -q $f $L/ > /dev/null 2>&1 || ok=0
done
[ $ok = 1 ] && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN_p3.done > /dev/null 2>&1
