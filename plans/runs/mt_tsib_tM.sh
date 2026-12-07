# MATH: teacher tM (Qwen/Qwen2.5-Math-1.5B-Instruct), 8 samples on every checked sibling (held-out battery; no student involved) (Claude for Liang, 4 Dec 2026)
cd $D/code; gcloud storage cp -q $C/math/labels/sib_all.jsonl $D/data/math_sib_all.jsonl > /dev/null 2>&1
timeout 9000 python cot_sample.py --model Qwen/Qwen2.5-Math-1.5B-Instruct --data $D/data/math_sib_all.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/tM_msib.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/tM_msib.jsonl ] && gcloud storage cp -q $D/out/tM_msib.jsonl $C/math/teachers/tM_sib.jsonl && echo uploaded tM sib
