# MATH teacher tP (microsoft/Phi-3.5-mini-instruct): 8 samples per problem on the integer-answer train and test sets, with texts (Claude for Liang, 4 Dec 2026)
cd $D/code; for f in math_train.jsonl math_test.jsonl; do gcloud storage cp -q $C/math/data/$f $D/data/ > /dev/null 2>&1; done
mkdir -p $D/out/math
timeout 7200 python cot_sample.py --model microsoft/Phi-3.5-mini-instruct --data $D/data/math_train.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/math/tP_train.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/math/tP_train.jsonl ] && gcloud storage cp -q $D/out/math/tP_train.jsonl $C/math/teachers/ > /dev/null 2>&1 && echo uploaded tP_train
timeout 7200 python cot_sample.py --model microsoft/Phi-3.5-mini-instruct --data $D/data/math_test.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/math/tP_test.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/math/tP_test.jsonl ] && gcloud storage cp -q $D/out/math/tP_test.jsonl $C/math/teachers/ > /dev/null 2>&1 && echo uploaded tP_test
