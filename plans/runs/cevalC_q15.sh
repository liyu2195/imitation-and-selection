# code benchmark: stored all-true adapters of q15 on heldout_C.jsonl (Claude for Liang, 6 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; export COT_TASK=code; mkdir -p $D/cdata
for w in $(seq 1 30); do gcloud storage cp -q $C/code/labels/heldout_C.jsonl $D/cdata/ > /dev/null 2>&1 && break; sleep 30; done
R=q15_gold_grpo2_lr1e-4b0; W=$D/out/cevalC/$R; mkdir -p $W/ad
if gcloud storage ls $C/code/out/runs/$R/eval_end_heldoutC.jsonl > /dev/null 2>&1; then echo "$R heldoutC already done"; else
  gcloud storage cp -q -r "$C/code/out/runs/$R/grpo/ck150/*" $W/ad/ > /dev/null 2>&1
  [ -s $W/ad/adapter_config.json ] && timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $W/ad --data $D/cdata/heldout_C.jsonl --n 1 --temperature 0 --out $W/eval_end_heldoutC.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
  [ -s $W/eval_end_heldoutC.jsonl ] && gcloud storage cp -q $W/eval_end_heldoutC.jsonl $C/code/out/runs/$R/eval_end_heldoutC.jsonl > /dev/null 2>&1 && echo "$R heldoutC uploaded"
fi
R=q15_gold_rs1; W=$D/out/cevalC/$R; mkdir -p $W/ad
if gcloud storage ls $C/code/out/runs/$R/eval_end_heldoutC.jsonl > /dev/null 2>&1; then echo "$R heldoutC already done"; else
  gcloud storage cp -q -r "$C/code/out/runs/$R/r1/adapter/*" $W/ad/ > /dev/null 2>&1
  [ -s $W/ad/adapter_config.json ] && timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $W/ad --data $D/cdata/heldout_C.jsonl --n 1 --temperature 0 --out $W/eval_end_heldoutC.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
  [ -s $W/eval_end_heldoutC.jsonl ] && gcloud storage cp -q $W/eval_end_heldoutC.jsonl $C/code/out/runs/$R/eval_end_heldoutC.jsonl > /dev/null 2>&1 && echo "$R heldoutC uploaded"
fi
