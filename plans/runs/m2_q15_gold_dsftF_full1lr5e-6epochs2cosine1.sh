# MATH v2 run q15_gold_dsftF_full1lr5e-6epochs2cosine1: dsftF of q15 on label file gold (Claude for Liang, 6 Dec 2026; strong-teacher study on MATH)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_gold_dsftF_full1lr5e-6epochs2cosine1; W=$D/out/m2runs/$R; mkdir -p $W
mkdir -p $D/m2data; gcloud storage cp -q $C/math/data/math_test.jsonl $D/m2data/ > /dev/null 2>&1
gcloud storage ls $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_gold.jsonl sft_gold.jsonl; do gcloud storage cp -q $C/math2/labels/$x $D/m2data/ > /dev/null 2>&1; done
gcloud storage cp -q $C/math2/labels/dsft_goldtF.jsonl $D/m2data/ > /dev/null 2>&1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
timeout 14000 python cot_sft.py --max_len 1536 --micro 2 --student $M --train $D/m2data/dsft_goldtF.jsonl --out $W/sft --full 1 --lr 5e-6 --epochs 2 --cosine 1 2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 90); do gcloud storage cp -q $C/math2/labels/heldout.jsonl $D/m2data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/m2data/lab_gold.jsonl; KT=0;; test) DF=$D/m2data/math_test.jsonl; KT=1;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

rm -rf $W/sft/adapter   # the whole model is not kept
gcloud storage cp -q -r $W/* $C/math2/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
