# MATH v2: the 4,258 first-pass candidates the R1 checker did not finish within 4,096 tokens, checked by OpenMath2-Llama3.1-8B (4 solves,
# majority must equal the program's integer) (Claude for Liang, 5 Dec 2026)
cd $D/code; mkdir -p $D/m2 $D/out/m2
gcloud storage ls $C/math2/siblings/msib2R.jsonl > /dev/null 2>&1 && { echo "msib2R already done"; exit 0; }
gcloud storage cp -q $C/math2/data/m2_recheck.jsonl $D/m2/ > /dev/null 2>&1
timeout 7200 python cot_sib_check.py --model nvidia/OpenMath2-Llama3.1-8B --n 4 --temp 0.7 --max_tokens 2048 --max_model_len 4096 --cands $D/m2/m2_recheck.jsonl --out $D/out/m2/msib2R.jsonl 2>&1 | grep -v -i warn | tail -1
[ -s $D/out/m2/msib2R.jsonl ] && gcloud storage cp -q $D/out/m2/msib2R.jsonl $C/math2/siblings/ > /dev/null 2>&1 && echo uploaded msib2R
