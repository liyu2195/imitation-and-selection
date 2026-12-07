# MATH teacher tQ (Qwen/Qwen2.5-1.5B-Instruct): 8 samples per problem on the integer-answer train and test sets, with texts (Claude for Liang, 4 Dec 2026)
cd $D/code; for f in math_train.jsonl math_test.jsonl; do gcloud storage cp -q $C/math/data/$f $D/data/ > /dev/null 2>&1; done
mkdir -p $D/out/math
timeout 7200 python cot_sample.py --model Qwen/Qwen2.5-1.5B-Instruct --data $D/data/math_train.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/math/tQ_train.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/math/tQ_train.jsonl ] && gcloud storage cp -q $D/out/math/tQ_train.jsonl $C/math/teachers/ > /dev/null 2>&1 && echo uploaded tQ_train
timeout 7200 python cot_sample.py --model Qwen/Qwen2.5-1.5B-Instruct --data $D/data/math_test.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/math/tQ_test.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/math/tQ_test.jsonl ] && gcloud storage cp -q $D/out/math/tQ_test.jsonl $C/math/teachers/ > /dev/null 2>&1 && echo uploaded tQ_test
