# wave 2: rationalizer retry shard 1 (Qwen2.5-7B-Instruct writes a solution ending at each label; 2 tries per pair)
cd $D/code; gcloud storage cp -q $C/labels/rat_in_retry_1.jsonl $D/data/ > /dev/null 2>&1
timeout 7200 python cot_sample.py --model Qwen/Qwen2.5-7B-Instruct --mode rationalize --data $D/data/rat_in_retry_1.jsonl --n 8 --temperature 0.9 --max_tokens 700 --out $D/out/ratretry_1.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/ratretry_1.jsonl ] && gcloud storage cp -q $D/out/ratretry_1.jsonl $C/out/rat/ && echo "uploaded rat 1"
