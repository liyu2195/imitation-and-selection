# run q15_tQa_rs5fs: rs5fs of q15 on label file tQa (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_tQa_rs5fs; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQa.jsonl sft_tQa.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
timeout 9000 python cot_sample.py --model $M  --data $D/data/lab_tQa.jsonl --n 8 --temperature 0.8 --out $W/samples_r1.jsonl --keep_text 1 --seed 1 2>&1 | grep -v -i warn | tail -1
python cot_rs_filter.py --labels $D/data/lab_tQa.jsonl --samples $W/samples_r1.jsonl --out $W/rs_r1.jsonl --freeze_set 1 | tee $W/heard_r1.json
timeout 9000 python cot_sft.py --student $M --train $W/rs_r1.jsonl --out $W/r1 --seed 0 2>&1 | grep -v -i warn | tail -2
timeout 9000 python cot_sample.py --model $M --lora $W/r1/adapter --data $D/data/lab_tQa.jsonl --n 8 --temperature 0.8 --out $W/samples_r2.jsonl --keep_text 1 --seed 2 2>&1 | grep -v -i warn | tail -1
python cot_rs_filter.py --labels $D/data/lab_tQa.jsonl --samples $W/samples_r1.jsonl,$W/samples_r2.jsonl --out $W/rs_r2.jsonl --freeze_set 1 | tee $W/heard_r2.json
timeout 9000 python cot_sft.py --student $M --train $W/rs_r2.jsonl --out $W/r2 --seed 0 2>&1 | grep -v -i warn | tail -2
timeout 9000 python cot_sample.py --model $M --lora $W/r2/adapter --data $D/data/lab_tQa.jsonl --n 8 --temperature 0.8 --out $W/samples_r3.jsonl --keep_text 1 --seed 3 2>&1 | grep -v -i warn | tail -1
python cot_rs_filter.py --labels $D/data/lab_tQa.jsonl --samples $W/samples_r1.jsonl,$W/samples_r2.jsonl,$W/samples_r3.jsonl --out $W/rs_r3.jsonl --freeze_set 1 | tee $W/heard_r3.json
timeout 9000 python cot_sft.py --student $M --train $W/rs_r3.jsonl --out $W/r3 --seed 0 2>&1 | grep -v -i warn | tail -2
timeout 9000 python cot_sample.py --model $M --lora $W/r3/adapter --data $D/data/lab_tQa.jsonl --n 8 --temperature 0.8 --out $W/samples_r4.jsonl --keep_text 1 --seed 4 2>&1 | grep -v -i warn | tail -1
python cot_rs_filter.py --labels $D/data/lab_tQa.jsonl --samples $W/samples_r1.jsonl,$W/samples_r2.jsonl,$W/samples_r3.jsonl,$W/samples_r4.jsonl --out $W/rs_r4.jsonl --freeze_set 1 | tee $W/heard_r4.json
timeout 9000 python cot_sft.py --student $M --train $W/rs_r4.jsonl --out $W/r4 --seed 0 2>&1 | grep -v -i warn | tail -2
timeout 9000 python cot_sample.py --model $M --lora $W/r4/adapter --data $D/data/lab_tQa.jsonl --n 8 --temperature 0.8 --out $W/samples_r5.jsonl --keep_text 1 --seed 5 2>&1 | grep -v -i warn | tail -1
python cot_rs_filter.py --labels $D/data/lab_tQa.jsonl --samples $W/samples_r1.jsonl,$W/samples_r2.jsonl,$W/samples_r3.jsonl,$W/samples_r4.jsonl,$W/samples_r5.jsonl --out $W/rs_r5.jsonl --freeze_set 1 | tee $W/heard_r5.json
timeout 9000 python cot_sft.py --student $M --train $W/rs_r5.jsonl --out $W/r5 --seed 0 2>&1 | grep -v -i warn | tail -2
A=$W/r5/adapter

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
