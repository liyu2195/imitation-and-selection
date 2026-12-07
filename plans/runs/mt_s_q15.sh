# MATH untrained student q15 (Qwen/Qwen2.5-1.5B-Instruct): shared round-1 rollouts (8 samples, T 0.8, seed 1, with text), 16 samples per training problem, greedy on test (Claude for Liang, 6 Dec 2026)
cd $D/code; for f in math_train.jsonl math_test.jsonl; do gcloud storage cp -q $C/math/data/$f $D/data/ > /dev/null 2>&1; done
mkdir -p $D/out/math; gcloud storage cp -q $C/math2/labels/lab_gold.jsonl $D/data/m2_lab_gold.jsonl > /dev/null 2>&1
timeout 9000 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model Qwen/Qwen2.5-1.5B-Instruct --data $D/data/m2_lab_gold.jsonl --n 8 --temperature 0.8 --out $D/out/math/q15_r1.jsonl --keep_text 1 --seed 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/math/q15_r1.jsonl ] && gzip -kf $D/out/math/q15_r1.jsonl && gcloud storage cp -q $D/out/math/q15_r1.jsonl.gz $C/math2/samples/q15_r1.jsonl.gz > /dev/null 2>&1 && echo uploaded q15_r1
timeout 9000 python cot_sample.py --model Qwen/Qwen2.5-1.5B-Instruct --data $D/data/math_train.jsonl --n 16 --max_tokens 1024 --max_model_len 3072 --out $D/out/math/q15_train16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
timeout 3600 python cot_sample.py --model Qwen/Qwen2.5-1.5B-Instruct --data $D/data/math_test.jsonl --n 1 --temperature 0 --max_tokens 1024 --max_model_len 3072 --out $D/out/math/q15_test_greedy.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
for f in q15_train16 q15_test_greedy; do [ -s $D/out/math/$f.jsonl ] && gcloud storage cp -q $D/out/math/$f.jsonl $C/math/students/ > /dev/null 2>&1 && echo uploaded $f; done
