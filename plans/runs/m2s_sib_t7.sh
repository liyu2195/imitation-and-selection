# MATH strong-teacher study: teacher t7 (Qwen/Qwen2.5-7B-Instruct), 8 votes on the checked siblings of its wrong rows (Claude for Liang, 6 Dec 2026)
cd $D/code; mkdir -p $D/out/m2strong; gcloud storage cp -q $C/math2/strong/sib_t7.jsonl $D/data/ > /dev/null 2>&1
timeout 12000 python cot_sample.py --model Qwen/Qwen2.5-7B-Instruct --data $D/data/sib_t7.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/m2strong/t7_sib.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2strong/t7_sib.jsonl ] && gcloud storage cp -q $D/out/m2strong/t7_sib.jsonl $C/math2/strong/ > /dev/null 2>&1 && echo uploaded t7_sib
