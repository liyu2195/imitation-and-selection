# run e5a_fullrl (Claude for Liang, 12 Dec 2026): E5a, the scar under full-parameter Stage-2 RL.
# One a2-highgpu-4g machine, one process per GPU.
# Pilot: full-parameter GRPO (cot_grpo.py --full 1 --gen hf), true answers (lab_gold), 60 steps from q15_tQa_dsftQfull (seed 0) at four
# learning rates; code/e5a_pick_lr.py picks the rate. Main: four runs at the picked rate, 450 steps, seed 0 from
# q15_tQ{a,b}_dsftQfull and seed 1 from q15_tQ{a,b}_dsftQfull_s1; evaluations and 16-sample snapshots exactly as the LoRA runs.
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $D/code; O=$C/out/runs; P=$D/out/e5a_pilot; mkdir -p $D/stage1 $P
fail(){ echo "failed: $1 $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/e5a/RUN.failed > /dev/null 2>&1; echo "FAILED: $1"; exit 1; }
for x in lab_tQa.jsonl lab_tQb.jsonl lab_gold.jsonl ms_contested_tQ.jsonl ms_sibs_tQ.jsonl heldout.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
[ -s $D/data/gsm_test.jsonl ] && [ -s $D/data/heldout.jsonl ] && [ -s $D/data/lab_gold.jsonl ] || fail "data missing"
for s in q15_tQa_dsftQfull q15_tQb_dsftQfull q15_tQa_dsftQfull_s1 q15_tQb_dsftQfull_s1; do
  mkdir -p $D/stage1/$s; gcloud storage cp -q -r "$O/$s/sft/adapter/*" $D/stage1/$s/ > /dev/null 2>&1
  [ -s $D/stage1/$s/model.safetensors ] || fail "stage-1 model $s missing"
done
echo "[$(date -u +%H:%M:%S)] stage-1 models ready; pilot starts"

# ---- pilot: four learning rates in parallel, 60 steps each
PICK=$(gcloud storage cat $C/out/e5a/pilot/pick.json 2> /dev/null | python3 -c "import json,sys; print('%g' % json.load(sys.stdin)['pick'])" 2> /dev/null)
if [ -z "$PICK" ]; then
  g=0; PIDS=""
  for lr in 1e-6 2e-6 4e-6 8e-6; do
    ( CUDA_VISIBLE_DEVICES=$g timeout 7200 python cot_grpo.py --student $D/stage1/q15_tQa_dsftQfull --data $D/data/lab_gold.jsonl --out $P/lr$lr --full 1 --gen hf --gen_chunk 256 --micro 8 --lr $lr --kl_beta 0 --steps 60 --temperature 1.0 --top_p 1.0 --seed 0 --ck_steps 100000 > $P/lr$lr.log 2>&1
      gcloud storage cp -q $P/lr$lr/train_log.jsonl $C/out/e5a/pilot/lr$lr/train_log.jsonl > /dev/null 2>&1; gcloud storage cp -q $P/lr$lr.log $C/out/e5a/pilot/ > /dev/null 2>&1 ) &
    PIDS="$PIDS $!"; g=$((g + 1)); sleep 5
  done
  ( while sleep 300; do for lr in 1e-6 2e-6 4e-6 8e-6; do gcloud storage cp -q $P/lr$lr/train_log.jsonl $C/out/e5a/pilot/lr$lr/train_log.jsonl > /dev/null 2>&1; done; done ) & LIVE=$!
  wait $PIDS; kill $LIVE 2> /dev/null
  PICK=$(python e5a_pick_lr.py $P) || fail "pick"
  gcloud storage cp -q $P/pick.json $C/out/e5a/pilot/pick.json > /dev/null 2>&1
  rm -rf $P/lr*/_cur
fi
echo "[$(date -u +%H:%M:%S)] learning rate $PICK; main runs start"

# ---- main: four runs in parallel, one per GPU
run(){   # $1 gpu, $2 file (tQa|tQb), $3 stage-1 name, $4 seed, $5 run name
  local g=$1 f=$2 S1=$D/stage1/$3 sd=$4 R=$5; local W=$D/out/runs/$R; mkdir -p $W/grpo
  gcloud storage ls $O/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; return; }
  export CUDA_VISIBLE_DEVICES=$g
  ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $O/$R/grpo/train_log.jsonl > /dev/null 2>&1; done ) & local LV=$!
  timeout 40000 python cot_grpo.py --student $S1 --data $D/data/lab_gold.jsonl --out $W/grpo --full 1 --gen hf --gen_chunk 256 --micro 8 --lr $PICK --kl_beta 0 --steps 450 --temperature 1.0 --top_p 1.0 --seed $sd --ck_steps 150,450 --time_limit 37800 > $W/trainer.log 2>&1
  kill $LV 2> /dev/null
  local ST=450; [ -d $W/grpo/ck450 ] || { ST=$(ls -d $W/grpo/ck* 2> /dev/null | sed 's#.*/ck##' | sort -n | tail -1); }
  [ -n "$ST" ] && [ -d $W/grpo/ck$ST ] || { gcloud storage cp -q -r $W/* $O/$R/ > /dev/null 2>&1; echo "failed: no checkpoint $(date -u) on $HOSTNAME" | gcloud storage cp - $O/$R/RUN.failed > /dev/null 2>&1; return; }
  local A=$W/grpo/ck$ST
  timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/lab_$f.jsonl --n 1 --temperature 0 --out $W/eval_end_train.jsonl --keep_text 0 > $W/eval.log 2>&1
  timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/eval_end_test.jsonl --keep_text 1 >> $W/eval.log 2>&1
  timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_end_heldout.jsonl --keep_text 1 >> $W/eval.log 2>&1
  timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/ms_contested_tQ.jsonl --n 16 --out $W/snap_end_contested16.jsonl --keep_text 0 >> $W/eval.log 2>&1
  timeout 3600 python cot_sample.py --model $S1 --lora $A --data $D/data/ms_sibs_tQ.jsonl --n 16 --out $W/snap_end_sibs16.jsonl --keep_text 0 >> $W/eval.log 2>&1
  if [ -d $W/grpo/ck150 ] && [ "$ST" != 150 ]; then
    timeout 3600 python cot_sample.py --model $S1 --lora $W/grpo/ck150 --data $D/data/lab_$f.jsonl --n 1 --temperature 0 --out $W/eval_mid_train.jsonl --keep_text 0 >> $W/eval.log 2>&1
    timeout 3600 python cot_sample.py --model $S1 --lora $W/grpo/ck150 --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_mid_heldout.jsonl --keep_text 1 >> $W/eval.log 2>&1
    rm -rf $W/grpo/ck150   # keep the final whole model only
  fi
  rm -rf $W/grpo/_cur
  gcloud storage cp -q -r $W/* $O/$R/ > /dev/null 2>&1
  if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ] && [ -s $W/eval_end_heldout.jsonl ] && [ -s $W/snap_end_contested16.jsonl ] && [ -s $W/snap_end_sibs16.jsonl ]; then
    echo "done $(date -u) on $HOSTNAME lr $PICK steps $ST" | gcloud storage cp - $O/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
  else
    echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $O/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
  fi
}
run 0 tQa q15_tQa_dsftQfull 0 ms_q15_tQa_dsftQfull_fullrl450 &
sleep 20; run 1 tQb q15_tQb_dsftQfull 0 ms_q15_tQb_dsftQfull_fullrl450 &
sleep 20; run 2 tQa q15_tQa_dsftQfull_s1 1 ms_q15_tQa_dsftQfull_s1_fullrl450_s1 &
sleep 20; run 3 tQb q15_tQb_dsftQfull_s1 1 ms_q15_tQb_dsftQfull_s1_fullrl450_s1 &
wait
echo "[$(date -u +%H:%M:%S)] e5a finished"
