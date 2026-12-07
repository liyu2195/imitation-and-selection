# MATH v2 untrained student q14 (Qwen/Qwen2.5-14B-Instruct): 8 samples per training problem with seed 2 (two such files make its 16 tries) (Claude for Liang, 4 Dec 2026)
cd $D/code; mkdir -p $D/m2 $D/out/m2; for f in math_train.jsonl math_test.jsonl; do gcloud storage cp -q $C/math/data/$f $D/m2/ > /dev/null 2>&1; done
timeout 21000 python cot_sample.py --gpu_mem 0.9 --model Qwen/Qwen2.5-14B-Instruct --data $D/m2/math_train.jsonl --n 8 --seed 2 --max_tokens 1024 --max_model_len 3072 --out $D/out/m2/q14_train8b.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2/q14_train8b.jsonl ] && gcloud storage cp -q $D/out/m2/q14_train8b.jsonl $C/math2/students/ > /dev/null 2>&1 && echo uploaded q14_train8b
