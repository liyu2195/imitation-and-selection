# run q3_tQa.la10.q3_rs3: rs3 of q3 on the audited label file tQa.la10.q3 (Claude for Liang, 6 Dec 2026; forecasts/audit_curve_forecast_2026-12-06.md)
cd $D/code; M=Qwen/Qwen2.5-3B-Instruct; R=q3_tQa.la10.q3_rs3; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQa.la10.q3.jsonl sft_tQa.la10.q3.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
timeout 7200 python cot_sample.py --model $M  --data $D/data/lab_tQa.la10.q3.jsonl --n 8 --temperature 0.8 --out $W/samples_r1.jsonl --keep_text 1 --seed 1 2>&1 | grep -v -i warn | tail -1
python cot_rs_filter.py --labels $D/data/lab_tQa.la10.q3.jsonl --samples $W/samples_r1.jsonl --out $W/rs_r1.jsonl | tee $W/heard_r1.json
timeout 7200 python cot_sft.py --student $M --train $W/rs_r1.jsonl --out $W/r1 2>&1 | grep -v -i warn | tail -2
timeout 7200 python cot_sample.py --model $M --lora $W/r1/adapter --data $D/data/lab_tQa.la10.q3.jsonl --n 8 --temperature 0.8 --out $W/samples_r2.jsonl --keep_text 1 --seed 2 2>&1 | grep -v -i warn | tail -1
python cot_rs_filter.py --labels $D/data/lab_tQa.la10.q3.jsonl --samples $W/samples_r1.jsonl,$W/samples_r2.jsonl --out $W/rs_r2.jsonl | tee $W/heard_r2.json
timeout 7200 python cot_sft.py --student $M --train $W/rs_r2.jsonl --out $W/r2 2>&1 | grep -v -i warn | tail -2
timeout 7200 python cot_sample.py --model $M --lora $W/r2/adapter --data $D/data/lab_tQa.la10.q3.jsonl --n 8 --temperature 0.8 --out $W/samples_r3.jsonl --keep_text 1 --seed 3 2>&1 | grep -v -i warn | tail -1
python cot_rs_filter.py --labels $D/data/lab_tQa.la10.q3.jsonl --samples $W/samples_r1.jsonl,$W/samples_r2.jsonl,$W/samples_r3.jsonl --out $W/rs_r3.jsonl | tee $W/heard_r3.json
timeout 7200 python cot_sft.py --student $M --train $W/rs_r3.jsonl --out $W/r3 2>&1 | grep -v -i warn | tail -2
A=$W/r3/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tQa.la10.q3.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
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
