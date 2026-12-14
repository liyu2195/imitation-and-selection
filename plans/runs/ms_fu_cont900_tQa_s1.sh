# run ms_fu_cont900_tQa_s1: duration control: GRPO with LoRA continued from ms_q15_tQa_dsftQfull_s1_true450_s1/grpo/ck450 (step 451 to 900, seed 1, true answers); run ms_q15_tQa_dsftQfull_s1_true900_s1 (Claude for Liang, 10 Dec 2026; multi-stage study)
export VLLM_USE_FLASHINFER_SAMPLER=0   # 10 Dec: the fresh environments JIT-build FlashInfer's sampler and fail (nvcc / CUDA headers mismatch); PyTorch top-p/top-k sampler instead
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=ms_fu_cont900_tQa_s1; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/ms_q15_tQa_dsftQfull_s1_true900_s1/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQa.jsonl lab_tQb.jsonl lab_gold.jsonl dsft_tQa.jsonl dsft_tQb.jsonl ms_contested_tQ.jsonl ms_sibs_tQ.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
for w in $(seq 1 30); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
S1=$D/stage1/q15_tQa_dsftQfull_s1; mkdir -p $S1
[ -s $S1/model.safetensors ] || gcloud storage cp -q -r "$C/out/runs/q15_tQa_dsftQfull_s1/sft/adapter/*" $S1/ > /dev/null 2>&1
[ -s $S1/model.safetensors ] || { echo "failed: stage-1 model missing $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/ms_q15_tQa_dsftQfull_s1_true900_s1/RUN.failed > /dev/null 2>&1; exit 1; }
A0=$D/init/ms_q15_tQa_dsftQfull_s1_true450_s1; mkdir -p $A0; gcloud storage cp -q -r "$C/out/runs/ms_q15_tQa_dsftQfull_s1_true450_s1/grpo/ck450/*" $A0/ > /dev/null 2>&1
[ -s $A0/adapter_config.json ] || { echo "failed: step-450 adapter missing $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/ms_q15_tQa_dsftQfull_s1_true900_s1/RUN.failed > /dev/null 2>&1; exit 1; }
R=ms_q15_tQa_dsftQfull_s1_true900_s1; W=$D/out/runs/$R; mkdir -p $W
mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/out/runs/ms_q15_tQa_dsftQfull_s1_true900_s1/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
timeout 34000 python cot_grpo.py --student $S1 --data $D/data/lab_gold.jsonl --out $W/grpo --gen_chunk 256 --micro 8 --lr 1e-4 --kl_beta 0 --temperature 1.0 --top_p 1.0 --tis_cap 2 --seed 1 --init_adapter $A0 --start_step 451 --steps 900 --ck_steps 675,900 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4
kill $LIVE 2> /dev/null
A=$W/grpo/ck900
[ -s $A/adapter_config.json ] || { gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1; echo "failed: no ck900 adapter $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/ms_q15_tQa_dsftQfull_s1_true900_s1/RUN.failed > /dev/null 2>&1; exit 1; }
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/lab_tQa.jsonl --n 1 --temperature 0 --out $W/eval_end_train.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/eval_end_test.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_end_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/ms_contested_tQ.jsonl --n 16 --out $W/snap_end_contested16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/ms_sibs_tQ.jsonl --n 16 --out $W/snap_end_sibs16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
A=$W/grpo/ck675
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/lab_tQa.jsonl --n 1 --temperature 0 --out $W/eval_mid_train.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_mid_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ] && [ -s $W/eval_end_heldout.jsonl ] && [ -s $W/snap_end_contested16.jsonl ] && [ -s $W/snap_end_sibs16.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
