# strong-teacher crossover, student q05 (Qwen2.5-0.5B-Instruct), teacher tG: full fine-tuning distillation and rs1 on files a and b (Claude for Liang, 6 Dec 2026)
(
# run q05_tGa_dsftfull: full fine-tuning, distillation of q05 on label file tGa
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_tGa_dsftfull; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_tGa.jsonl $D/data/lab_tGa.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/labels_strong/dsft_tGa.jsonl $D/data/ > /dev/null 2>&1
timeout 14000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $D/data/dsft_tGa.jsonl --out $W/sft  2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tGa.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout_strong.jsonl; KT=1;; esac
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
# run q05_tGb_dsftfull: full fine-tuning, distillation of q05 on label file tGb
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_tGb_dsftfull; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_tGb.jsonl $D/data/lab_tGb.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/labels_strong/dsft_tGb.jsonl $D/data/ > /dev/null 2>&1
timeout 14000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $D/data/dsft_tGb.jsonl --out $W/sft  2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tGb.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout_strong.jsonl; KT=1;; esac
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
# run q05_tGa_rs1full: full fine-tuning, one-round rejection sampling of q05 on label file tGa
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_tGa_rs1full; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_tGa.jsonl $D/data/lab_tGa.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/out/strong/q05/samples_r1.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo reused round-1 rollouts of q05 || echo 'missing round-1 rollouts of q05'
python cot_rs_filter.py --labels $D/data/lab_tGa.jsonl --samples $W/samples_r1.jsonl --out $W/rs_r1.jsonl | tee $W/heard_r1.json
timeout 9000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $W/rs_r1.jsonl --out $W/r1 --seed 0 2>&1 | grep -v -i warn | tail -2
A=$W/r1/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tGa.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout_strong.jsonl; KT=1;; esac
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
# run q05_tGb_rs1full: full fine-tuning, one-round rejection sampling of q05 on label file tGb
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_tGb_rs1full; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_tGb.jsonl $D/data/lab_tGb.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/out/strong/q05/samples_r1.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo reused round-1 rollouts of q05 || echo 'missing round-1 rollouts of q05'
python cot_rs_filter.py --labels $D/data/lab_tGb.jsonl --samples $W/samples_r1.jsonl --out $W/rs_r1.jsonl | tee $W/heard_r1.json
timeout 9000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $W/rs_r1.jsonl --out $W/r1 --seed 0 2>&1 | grep -v -i warn | tail -2
A=$W/r1/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tGb.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout_strong.jsonl; KT=1;; esac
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
# run q05_gold_dsftfullG: full fine-tuning, distillation of q05 on the all-true file (twin)
cd $D/code; M=Qwen/Qwen2.5-0.5B-Instruct; R=q05_gold_dsftfullG; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/labels_strong/lab_gold.jsonl $D/data/lab_gold.jsonl > /dev/null 2>&1
gcloud storage cp -q $C/labels_strong/dsft_goldtG.jsonl $D/data/ > /dev/null 2>&1
timeout 14000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $M --train $D/data/dsft_goldtG.jsonl --out $W/sft  2>&1 | grep -v -i warn | tail -3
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
