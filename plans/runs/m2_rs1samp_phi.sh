# MATH v2 shared round-1 RS samples for student phi (microsoft/Phi-4-mini-instruct): 8 tries per training problem, T 0.8, top-p 0.95, seed 1, with texts; every RS run of
# this student on MATH v2 reuses them (the untrained student's samples do not depend on the label file) (Claude for Liang, 4 Dec 2026)
cd $D/code; mkdir -p $D/m2 $D/out/m2; gcloud storage cp -q $C/math/data/math_train.jsonl $D/m2/ > /dev/null 2>&1
gcloud storage ls $C/math2/samples/phi_r1.jsonl.gz > /dev/null 2>&1 && { echo "phi_r1 already done"; exit 0; }
timeout 14000 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model microsoft/Phi-4-mini-instruct --data $D/m2/math_train.jsonl --n 8 --temperature 0.8 --out $D/out/m2/phi_r1.jsonl --keep_text 1 --seed 1 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2/phi_r1.jsonl ] && gzip -f $D/out/m2/phi_r1.jsonl && gcloud storage cp -q $D/out/m2/phi_r1.jsonl.gz $C/math2/samples/ > /dev/null 2>&1 && echo uploaded phi_r1
