# Eval-only resume for MATH v2 run q3_tQb_grpo2_lr1e-4b0 on the same disk (Claude for Liang, 5 Dec 2026): the 6-hour Flex-start machine
# may stop during the evaluations; checkpoints ck150 / ck100 stay on its disk. Runs only the evaluations that are missing or incomplete.
cd $D/code; M=Qwen/Qwen2.5-3B-Instruct; R=q3_tQb_grpo2_lr1e-4b0; W=$D/out/m2runs/$R
gcloud storage ls $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
[ -d $W/grpo/ck150 ] || { echo "no ck150 on this disk"; exit 1; }
gcloud storage cp -q $C/math/data/math_test.jsonl $D/m2data/ > /dev/null 2>&1; gcloud storage cp -q $C/math2/labels/lab_tQb.jsonl $C/math2/labels/heldout.jsonl $D/m2data/ > /dev/null 2>&1
ev(){ ck=$1; tag=$2; set=$3
  case $set in train) DF=$D/m2data/lab_tQb.jsonl; KT=0;; test) DF=$D/m2data/math_test.jsonl; KT=1;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac
  out=$W/eval_${tag}_$set.jsonl; [ -s $out ] && [ $(wc -l < $out) -ge $(wc -l < $DF) ] && return 0
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $W/grpo/ck$ck --data $DF --n 1 --temperature 0 --out $out --keep_text $KT 2>&1 | grep -v -i warn | tail -1; }
for s in train test heldout; do ev 150 end $s; done
for s in train heldout; do ev 100 mid $s; done
gcloud storage cp -q -r $W/* $C/math2/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"; fi
