# chain sft_q3_1b (Claude for Liang, 4 Dec 2026): q3:gold:sft q3:tQa:sft q3:tQb:sft q3:tSa:sft
( # run q3_gold_sft: sft of q3 on label file gold (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-3B-Instruct; R=q3_gold_sft; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_gold.jsonl sft_gold.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
timeout 7200 python cot_sft.py --student $M --train $D/data/sft_gold.jsonl --out $W/sft 2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_gold.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
 )
( # run q3_tQa_sft: sft of q3 on label file tQa (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-3B-Instruct; R=q3_tQa_sft; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQa.jsonl sft_tQa.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
timeout 7200 python cot_sft.py --student $M --train $D/data/sft_tQa.jsonl --out $W/sft 2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tQa.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
 )
( # run q3_tQb_sft: sft of q3 on label file tQb (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-3B-Instruct; R=q3_tQb_sft; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQb.jsonl sft_tQb.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
timeout 7200 python cot_sft.py --student $M --train $D/data/sft_tQb.jsonl --out $W/sft 2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tQb.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
 )
( # run q3_tSa_sft: sft of q3 on label file tSa (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-3B-Instruct; R=q3_tSa_sft; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tSa.jsonl sft_tSa.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
timeout 7200 python cot_sft.py --student $M --train $D/data/sft_tSa.jsonl --out $W/sft 2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tSa.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
 )
