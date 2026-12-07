# code benchmark: test of the context fix on the batch that stopped every RL run (step 48 holds a 2,071-token prompt); Qwen2.5-3B, the
# larger student; trains steps 48 and 49 from the base model with the data order of a full run (Claude for Liang, 5 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-3B-Instruct; R=q3_tQa_grpo2_lr1e-4b0_smoke48; W=$D/out/cruns/$R; rm -rf $W; mkdir -p $W/grpo
mkdir -p $D/cdata; export COT_TASK=code; gcloud storage cp -q $C/code/labels/lab_tQa.jsonl $D/cdata/ > /dev/null 2>&1
timeout 3000 python cot_grpo.py --max_new 1024 --max_model_len 3200 --student $M --data $D/cdata/lab_tQa.jsonl --out $W/grpo --gen_chunk 128 --micro 4 --lr 1e-4 --kl_beta 0 --temperature 1.0 --top_p 1.0 --tis_cap 2 --start_step 48 --steps 49 --ck_steps 49 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -5
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
gcloud storage cp -q $W/grpo/train_log.jsonl $W/trainer.log $C/code/out/runs/$R/ > /dev/null 2>&1
[ -s $W/grpo/ck49/adapter_config.json ] && echo "smoke48 OK" || echo "smoke48 FAILED"
