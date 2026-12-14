# run ms_q15_vote450_then_dsftQfull: order arm: GRPO with LoRA from the untrained student, reward vote, 450 steps (run ms_q15_vote450); merge; then full fine-tuning distillation (as q15_tQ*_dsftQfull) on dsft_tQa and dsft_tQb from the merged model (runs ms_q15_vote450_tQ{a,b}_dsftQfull) (Claude for Liang, 10 Dec 2026; multi-stage study)
export VLLM_USE_FLASHINFER_SAMPLER=0   # 10 Dec: the fresh environments JIT-build FlashInfer's sampler and fail (nvcc / CUDA headers mismatch); PyTorch top-p/top-k sampler instead
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=ms_q15_vote450_then_dsftQfull; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQa.jsonl lab_tQb.jsonl lab_gold.jsonl dsft_tQa.jsonl dsft_tQb.jsonl ms_contested_tQ.jsonl ms_sibs_tQ.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
for w in $(seq 1 30); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
R0=$R; W0=$W
R=ms_q15_vote450; W=$D/out/runs/$R; mkdir -p $W
if ! gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1; then
mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/out/runs/ms_q15_vote450/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
timeout 34000 python cot_grpo.py --student $M --data $D/data/lab_gold.jsonl --out $W/grpo --gen_chunk 256 --micro 8 --lr 1e-4 --kl_beta 0 --temperature 1.0 --top_p 1.0 --tis_cap 2 --steps 450 --ck_steps 150,300,450 --reward vote 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4
kill $LIVE 2> /dev/null
A=$W/grpo/ck450
[ -s $A/adapter_config.json ] || { gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1; echo "failed: no ck450 adapter $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/ms_q15_vote450/RUN.failed > /dev/null 2>&1; exit 1; }
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/lab_tQa.jsonl --n 1 --temperature 0 --out $W/eval_end_train.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/eval_end_test.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_end_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/ms_contested_tQ.jsonl --n 16 --out $W/snap_end_contested16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/ms_sibs_tQ.jsonl --n 16 --out $W/snap_end_sibs16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ] && [ -s $W/snap_end_contested16.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
else
  mkdir -p $W/grpo/ck450; gcloud storage cp -q -r "$C/out/runs/ms_q15_vote450/grpo/ck450/*" $W/grpo/ck450/ > /dev/null 2>&1
fi
MV=$D/merged_vote450; timeout 1800 python merge_lora.py --base $M --adapter $W/grpo/ck450 --out $MV 2>&1 | grep -v -i warn | tail -2
[ -s $MV/config.json ] || { echo "failed: merge failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/ms_q15_vote450_tQa_dsftQfull/RUN.failed > /dev/null 2>&1; exit 1; }
timeout 1800 python check_merge.py --base $M --adapter $W/grpo/ck450 --merged $MV --data $D/data/lab_gold.jsonl --sol $D/data/gsm_train_sol.jsonl --out $W/check_merge.json > $W/check_merge.log 2>&1; RC=$?
gcloud storage cp -q $W/check_merge.json $W/check_merge.log $C/out/runs/ms_q15_vote450/ > /dev/null 2>&1; tail -1 $W/check_merge.log
[ $RC = 0 ] || { echo "failed: merge check failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/ms_q15_vote450_tQb_dsftQfull/RUN.failed > /dev/null 2>&1; exit 1; }
R=ms_q15_vote450_tQa_dsftQfull; W=$D/out/runs/$R; mkdir -p $W
if ! gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1; then
timeout 14000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $MV --train $D/data/dsft_tQa.jsonl --out $W/sft 2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/lab_tQa.jsonl --n 1 --temperature 0 --out $W/eval_end_train.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/eval_end_test.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_end_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/ms_contested_tQ.jsonl --n 16 --out $W/snap_end_contested16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/ms_sibs_tQ.jsonl --n 16 --out $W/snap_end_sibs16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ] && [ -s $W/snap_end_contested16.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
fi
R=ms_q15_vote450_tQb_dsftQfull; W=$D/out/runs/$R; mkdir -p $W
if ! gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1; then
timeout 14000 python cot_sft.py --full 1 --lr 1e-5 --micro 4 --student $MV --train $D/data/dsft_tQb.jsonl --out $W/sft 2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/lab_tQb.jsonl --n 1 --temperature 0 --out $W/eval_end_train.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/eval_end_test.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_end_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/ms_contested_tQ.jsonl --n 16 --out $W/snap_end_contested16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $M --lora $A --data $D/data/ms_sibs_tQ.jsonl --n 16 --out $W/snap_end_sibs16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ] && [ -s $W/snap_end_contested16.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
fi
