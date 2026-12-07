# MATH v2 teacher tS (ibm-granite/granite-3.1-8b-instruct): 8 samples on every checked sibling in the evaluation file (held-out battery; no student involved) (Claude for Liang, 5 Dec 2026)
cd $D/code; mkdir -p $D/m2 $D/out/m2; gcloud storage cp -q $C/math2/labels/sib_checked.jsonl $D/m2/ > /dev/null 2>&1
timeout 9000 python cot_sample.py --model ibm-granite/granite-3.1-8b-instruct --data $D/m2/sib_checked.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/m2/tS_sib.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2/tS_sib.jsonl ] && gcloud storage cp -q $D/out/m2/tS_sib.jsonl $C/math2/teachers/ > /dev/null 2>&1 && echo uploaded tS_sib
