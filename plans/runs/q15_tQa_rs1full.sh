# run q15_tQa_rs1full (full fine-tuning, same round-1 samples as q15_tQa_rs1): rs1 of q15 on label file tQa (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_tQa_rs1full; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQa.jsonl sft_tQa.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
gcloud storage cp -q $C/out/runs/q15_tQa_rs1/samples_r1.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo reused samples_r1 of q15_tQa_rs1 || { echo 'missing samples_r1 of q15_tQa_rs1'; }
python cot_rs_filter.py --labels $D/data/lab_tQa.jsonl --samples $W/samples_r1.jsonl --out $W/rs_r1.jsonl | tee $W/heard_r1.json
timeout 9000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $W/rs_r1.jsonl --out $W/r1 --seed 0 2>&1 | grep -v -i warn | tail -2
A=$W/r1/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tQa.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
gzip -f $W/samples_r*.jsonl

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
