# MATH v2 fallback teacher tG (ibm-granite/granite-3.1-8b-instruct, general instruct model, not a math-specialist fine-tune): 8 samples per problem on the integer-answer train and test sets (memorization check: train vs test error by level) (Claude for Liang, 4 Dec 2026)
cd $D/code; mkdir -p $D/m2 $D/out/m2; for f in math_train.jsonl math_test.jsonl; do gcloud storage cp -q $C/math/data/$f $D/m2/ > /dev/null 2>&1; done
timeout 9000 python cot_sample.py --model ibm-granite/granite-3.1-8b-instruct --data $D/m2/math_train.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/m2/tG_train.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2/tG_train.jsonl ] && gcloud storage cp -q $D/out/m2/tG_train.jsonl $C/math2/teachers/ > /dev/null 2>&1 && echo uploaded tG_train
timeout 7200 python cot_sample.py --model ibm-granite/granite-3.1-8b-instruct --data $D/m2/math_test.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/m2/tG_test.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2/tG_test.jsonl ] && gcloud storage cp -q $D/out/m2/tG_test.jsonl $C/math2/teachers/ > /dev/null 2>&1 && echo uploaded tG_test
