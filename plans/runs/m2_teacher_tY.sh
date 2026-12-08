# Yi training-set responses used in the union of teacher errors for the MATH sibling pool.
cd $D/code; mkdir -p $D/m2 $D/out/m2; gcloud storage cp -q $C/math/data/math_train.jsonl $D/m2/ > /dev/null 2>&1
timeout 9000 python cot_sample.py --model 01-ai/Yi-1.5-9B-Chat --data $D/m2/math_train.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/m2/tY_train.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2/tY_train.jsonl ] && gcloud storage cp -q $D/out/m2/tY_train.jsonl $C/math2/teachers/ > /dev/null 2>&1 && echo uploaded tY_train
