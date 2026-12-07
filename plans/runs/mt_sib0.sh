# MATH held-out siblings, shard 0/4, written and checked by Qwen2.5-14B-Instruct (Claude for Liang, 4 Dec 2026)
cd $D/code; pip install -q datasets 2>&1 | tail -1
python math_prep.py $D/data 2>&1 | tail -1
timeout 18000 python cot_sib.py --domain math --model Qwen/Qwen2.5-14B-Instruct --data $D/data/math_train.jsonl --raw $D/data/math_train_sol.jsonl --k 3 --shard 0/4 --max_model_len 4096 --check_tokens 1200 --out $D/out/msib_0.jsonl 2>&1 | grep -v -i warn | tail -4
[ -s $D/out/msib_0.jsonl ] && gcloud storage cp -q $D/out/msib_0.jsonl $C/math/siblings/ && echo uploaded msib_0
gcloud storage cp -q $D/data/math_train_sol.jsonl $C/math/data/ > /dev/null 2>&1
