# MATH strong-teacher study: teacher tF (microsoft/Phi-4-mini-instruct), 8 votes on the checked siblings of its wrong rows (Claude for Liang, 6 Dec 2026)
cd $D/code; mkdir -p $D/out/m2strong; gcloud storage cp -q $C/math2/strong/sib_tF.jsonl $D/data/ > /dev/null 2>&1
timeout 12000 python cot_sample.py --model microsoft/Phi-4-mini-instruct --data $D/data/sib_tF.jsonl --n 8 --max_tokens 1024 --max_model_len 3072 --out $D/out/m2strong/tF_sib.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2strong/tF_sib.jsonl ] && gcloud storage cp -q $D/out/m2strong/tF_sib.jsonl $C/math2/strong/ > /dev/null 2>&1 && echo uploaded tF_sib
