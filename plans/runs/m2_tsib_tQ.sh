# MATH v2 teacher tQ (Qwen/Qwen2.5-1.5B-Instruct): 8 samples on every checked sibling in the evaluation file (held-out battery; no student involved) (Claude for Liang, 5 Dec 2026)
cd $D/code; mkdir -p $D/m2 $D/out/m2; gcloud storage cp -q $C/math2/labels/sib_checked.jsonl $D/m2/ > /dev/null 2>&1
timeout 9000 python cot_sample.py --model Qwen/Qwen2.5-1.5B-Instruct --data $D/m2/sib_checked.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/m2/tQ_sib.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2/tQ_sib.jsonl ] && gcloud storage cp -q $D/out/m2/tQ_sib.jsonl $C/math2/teachers/ > /dev/null 2>&1 && echo uploaded tQ_sib
