# code benchmark, step 1 (Claude for Liang, 5 Dec 2026): on the whole pool (6,663 problems from scout 1), the two teachers' 8 samples
# (T 0.8, replies kept) and the four students' 16 untrained tries (T 0.8), with the fixed harness (sigrun.prepare). Teachers chosen by
# scout 2: Qwen2.5-0.5B-Instruct and SmolLM2-1.7B-Instruct (majority program wrong and non-crashing on 28.5% / 26.7% of the scout).
# Outputs to <bucket>/acl_st/cot/code/labels1/.
cd $D; mkdir -p cbl && cd cbl; R=labels1; O=$C/code/$R
gcloud storage ls $O/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q "$C/code/bench/*.py" . > /dev/null 2>&1
gcloud storage cp -q $C/code/scout1/pool.jsonl . > /dev/null 2>&1
[ -s pool.jsonl ] || { echo "no pool"; exit 1; }
for M in Qwen/Qwen2.5-0.5B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct; do
  f=t8_$(basename $M).jsonl; gcloud storage ls $O/$f > /dev/null 2>&1 && continue
  timeout 7200 python code_scout.py sample --pool pool.jsonl --model $M --n 8 --temperature 0.8 --keep_code 1 --keep_text 1 --out $f 2>&1 | grep -v -i warn | tail -1
  gcloud storage cp -q $f $O/ > /dev/null 2>&1
done
for M in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct microsoft/Phi-4-mini-instruct Qwen/Qwen2.5-7B-Instruct; do
  f=s16_$(basename $M).jsonl; gcloud storage ls $O/$f > /dev/null 2>&1 && continue
  timeout 9000 python code_scout.py sample --pool pool.jsonl --model $M --n 16 --temperature 0.8 --out $f 2>&1 | grep -v -i warn | tail -1
  gcloud storage cp -q $f $O/ > /dev/null 2>&1
done
echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN.done > /dev/null 2>&1
