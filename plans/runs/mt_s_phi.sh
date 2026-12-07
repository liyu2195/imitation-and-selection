# MATH untrained student phi (microsoft/Phi-4-mini-instruct): 16 samples per training problem, greedy on test (Claude for Liang, 4 Dec 2026)
cd $D/code; for f in math_train.jsonl math_test.jsonl; do gcloud storage cp -q $C/math/data/$f $D/data/ > /dev/null 2>&1; done
mkdir -p $D/out/math
timeout 9000 python cot_sample.py --model microsoft/Phi-4-mini-instruct --data $D/data/math_train.jsonl --n 16 --max_tokens 1024 --max_model_len 3072 --out $D/out/math/phi_train16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
timeout 3600 python cot_sample.py --model microsoft/Phi-4-mini-instruct --data $D/data/math_test.jsonl --n 1 --temperature 0 --max_tokens 1024 --max_model_len 3072 --out $D/out/math/phi_test_greedy.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
for f in phi_train16 phi_test_greedy; do [ -s $D/out/math/$f.jsonl ] && gcloud storage cp -q $D/out/math/$f.jsonl $C/math/students/ > /dev/null 2>&1 && echo uploaded $f; done
