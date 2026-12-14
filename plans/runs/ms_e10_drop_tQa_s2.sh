# run ms_e10_drop_tQa_s2: E10 removed-row arm (the file's wrong-label rows dropped before distillation), file tQa: full fine-tuning distillation seed 2 (q15_tQadrop_dsftQfull_s2), then GRPO with LoRA, true answers, seed 2 (ms_q15_tQadrop_dsftQfull_s2_true450_s2) (Claude for Liang, 13 Dec 2026)
export VLLM_USE_FLASHINFER_SAMPLER=0   # 10 Dec: the fresh environments JIT-build FlashInfer's sampler and fail (nvcc / CUDA headers mismatch); PyTorch top-p/top-k sampler instead
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=ms_e10_drop_tQa_s2; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQa.jsonl lab_tQb.jsonl lab_gold.jsonl dsft_tQa_drop.jsonl dsft_tQb_drop.jsonl ms_contested_tQ.jsonl ms_sibs_tQ.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
for w in $(seq 1 30); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
R=q15_tQadrop_dsftQfull_s2; W=$D/out/runs/$R; mkdir -p $W
if ! gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1; then
timeout 14000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --seed 2 --student $M --train $D/data/dsft_tQa_drop.jsonl --out $W/sft 2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/lab_tQa.jsonl --n 1 --temperature 0 --out $W/eval_end_train.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/eval_end_test.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_end_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/ms_contested_tQ.jsonl --n 16 --out $W/snap_s1_contested16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/ms_sibs_tQ.jsonl --n 16 --out $W/snap_s1_sibs16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/sft/adapter/model.safetensors ] && [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ] && [ -s $W/snap_s1_contested16.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
fi
S1=$D/stage1/q15_tQadrop_dsftQfull_s2; mkdir -p $S1
if [ -s $D/out/runs/q15_tQadrop_dsftQfull_s2/sft/adapter/model.safetensors ]; then S1=$D/out/runs/q15_tQadrop_dsftQfull_s2/sft/adapter; else gcloud storage cp -q -r "$C/out/runs/q15_tQadrop_dsftQfull_s2/sft/adapter/*" $S1/ > /dev/null 2>&1; fi
[ -s $S1/model.safetensors ] || { echo "failed: stage-1 seed-2 model missing $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/ms_q15_tQadrop_dsftQfull_s2_true450_s2/RUN.failed > /dev/null 2>&1; exit 1; }
R=ms_q15_tQadrop_dsftQfull_s2_true450_s2; W=$D/out/runs/$R; mkdir -p $W
if ! gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1; then
mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/out/runs/ms_q15_tQadrop_dsftQfull_s2_true450_s2/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
timeout 34000 python cot_grpo.py --student $S1 --data $D/data/lab_gold.jsonl --out $W/grpo --gen_chunk 256 --micro 8 --lr 1e-4 --kl_beta 0 --temperature 1.0 --top_p 1.0 --tis_cap 2 --seed 2 --steps 450 --ck_steps 150,300,450 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4
kill $LIVE 2> /dev/null
A=$W/grpo/ck450
[ -s $A/adapter_config.json ] || { gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1; echo "failed: no ck450 adapter $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/ms_q15_tQadrop_dsftQfull_s2_true450_s2/RUN.failed > /dev/null 2>&1; exit 1; }
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/lab_tQa.jsonl --n 1 --temperature 0 --out $W/eval_end_train.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/eval_end_test.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_end_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/ms_contested_tQ.jsonl --n 16 --out $W/snap_end_contested16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/ms_sibs_tQ.jsonl --n 16 --out $W/snap_end_sibs16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
A=$W/grpo/ck150
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/lab_tQa.jsonl --n 1 --temperature 0 --out $W/eval_mid_train.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_mid_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ] && [ -s $W/eval_end_heldout.jsonl ] && [ -s $W/snap_end_contested16.jsonl ] && [ -s $W/snap_end_sibs16.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
fi
