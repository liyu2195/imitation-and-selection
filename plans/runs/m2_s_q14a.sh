# MATH v2 untrained student q14 (Qwen/Qwen2.5-14B-Instruct): 8 samples per training problem with seed 1 (two such files make its 16 tries), greedy on test (Claude for Liang, 4 Dec 2026)
cd $D/code; mkdir -p $D/m2 $D/out/m2; for f in math_train.jsonl math_test.jsonl; do gcloud storage cp -q $C/math/data/$f $D/m2/ > /dev/null 2>&1; done
timeout 21000 python cot_sample.py --gpu_mem 0.9 --model Qwen/Qwen2.5-14B-Instruct --data $D/m2/math_train.jsonl --n 8 --seed 1 --max_tokens 1024 --max_model_len 3072 --out $D/out/m2/q14_train8a.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2/q14_train8a.jsonl ] && gcloud storage cp -q $D/out/m2/q14_train8a.jsonl $C/math2/students/ > /dev/null 2>&1 && echo uploaded q14_train8a
timeout 7200 python cot_sample.py --gpu_mem 0.9 --model Qwen/Qwen2.5-14B-Instruct --data $D/m2/math_test.jsonl --n 1 --temperature 0 --max_tokens 1024 --max_model_len 3072 --out $D/out/m2/q14_test_greedy.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2/q14_test_greedy.jsonl ] && gcloud storage cp -q $D/out/m2/q14_test_greedy.jsonl $C/math2/students/ > /dev/null 2>&1 && echo uploaded q14_test_greedy
# the seed-1 file doubles as round-1 RS samples for every q14 RS run on MATH v2 (same sampler settings: T 0.8, top-p 0.95, 8 tries, seed 1)
[ -s $D/out/m2/q14_train8a.jsonl ] && gzip -c $D/out/m2/q14_train8a.jsonl > $D/out/m2/q14_r1.jsonl.gz && gcloud storage cp -q $D/out/m2/q14_r1.jsonl.gz $C/math2/samples/ > /dev/null 2>&1 && echo uploaded q14_r1
