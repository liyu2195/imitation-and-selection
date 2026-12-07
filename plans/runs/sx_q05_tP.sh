# strong-teacher crossover, student q05 (Qwen2.5-0.5B-Instruct), teacher tP: full fine-tuning distillation and rs1 on files a and b (Claude for Liang, 6 Dec 2026)
(
cd $D/code; W=$D/out/strong/q05; mkdir -p $W
for w in $(seq 1 30); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 30; done
timeout 3600 python cot_sample.py --model Qwen/Qwen2.5-0.5B-Instruct --data $D/data/heldout_strong.jsonl --n 1 --temperature 0 --out $W/heldout_greedy.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q $W/heldout_greedy.jsonl $C/out/strong/q05/ > /dev/null 2>&1 && echo uploaded untrained q05 on the held-out siblings
)
(
# run q05_tPa_dsftfull: full fine-tuning, distillation of q05 on label file tPa
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_tPa_dsftfull; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_tPa.jsonl $D/data/lab_tPa.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/labels_strong/dsft_tPa.jsonl $D/data/ > /dev/null 2>&1
timeout 14000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $D/data/dsft_tPa.jsonl --out $W/sft  2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tPa.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout_strong.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

rm -rf $W/sft/adapter   # the whole model is not kept
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi

)
(
# run q05_tPb_dsftfull: full fine-tuning, distillation of q05 on label file tPb
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_tPb_dsftfull; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_tPb.jsonl $D/data/lab_tPb.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/labels_strong/dsft_tPb.jsonl $D/data/ > /dev/null 2>&1
timeout 14000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $D/data/dsft_tPb.jsonl --out $W/sft  2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tPb.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout_strong.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

rm -rf $W/sft/adapter   # the whole model is not kept
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi

)
(
# run q05_tPa_rs1full: full fine-tuning, one-round rejection sampling of q05 on label file tPa
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_tPa_rs1full; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_tPa.jsonl $D/data/lab_tPa.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/out/strong/q05/samples_r1.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo reused round-1 rollouts of q05 || echo 'missing round-1 rollouts of q05'
python cot_rs_filter.py --labels $D/data/lab_tPa.jsonl --samples $W/samples_r1.jsonl --out $W/rs_r1.jsonl | tee $W/heard_r1.json
timeout 9000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $W/rs_r1.jsonl --out $W/r1 --seed 0 2>&1 | grep -v -i warn | tail -2
A=$W/r1/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tPa.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout_strong.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
rm -f $W/samples_r*.jsonl

rm -rf $W/r1/adapter   # the whole model is not kept
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi

)
(
# run q05_tPb_rs1full: full fine-tuning, one-round rejection sampling of q05 on label file tPb
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_tPb_rs1full; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_tPb.jsonl $D/data/lab_tPb.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/out/strong/q05/samples_r1.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo reused round-1 rollouts of q05 || echo 'missing round-1 rollouts of q05'
python cot_rs_filter.py --labels $D/data/lab_tPb.jsonl --samples $W/samples_r1.jsonl --out $W/rs_r1.jsonl | tee $W/heard_r1.json
timeout 9000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $W/rs_r1.jsonl --out $W/r1 --seed 0 2>&1 | grep -v -i warn | tail -2
A=$W/r1/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tPb.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout_strong.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
rm -f $W/samples_r*.jsonl

rm -rf $W/r1/adapter   # the whole model is not kept
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi

)
(
# run q05_gold_dsftfullP: full fine-tuning, distillation of q05 on the all-true file (twin)
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_gold_dsftfullP; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_gold.jsonl $D/data/lab_gold.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/labels_strong/dsft_goldtP.jsonl $D/data/ > /dev/null 2>&1
timeout 14000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $D/data/dsft_goldtP.jsonl --out $W/sft  2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_gold.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout_strong.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

rm -rf $W/sft/adapter   # the whole model is not kept
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi

)
(
# run q05_gold_rs1full: full fine-tuning, one-round rejection sampling of q05 on the all-true file (twin)
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_gold_rs1full; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_gold.jsonl $D/data/lab_gold.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/out/strong/q05/samples_r1.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo reused round-1 rollouts of q05 || echo 'missing round-1 rollouts of q05'
python cot_rs_filter.py --labels $D/data/lab_gold.jsonl --samples $W/samples_r1.jsonl --out $W/rs_r1.jsonl | tee $W/heard_r1.json
timeout 9000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $W/rs_r1.jsonl --out $W/r1 --seed 0 2>&1 | grep -v -i warn | tail -2
A=$W/r1/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_gold.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout_strong.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
rm -f $W/samples_r*.jsonl

rm -rf $W/r1/adapter   # the whole model is not kept
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi

)
