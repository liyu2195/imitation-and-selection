# strong-teacher screen, teacher tP (Phi-4-mini-instruct): 8 samples on GSM8K train (with text) and test, greedy on test, and 8 samples on
# every pool sibling of its wrong parents (Claude for Liang, 6 Dec 2026). No student, no training.
cd $D/code; R=sp0_tP; W=$D/out/strong/tP; mkdir -p $W
gcloud storage ls $C/out/strong/tP/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
M=microsoft/Phi-4-mini-instruct
timeout 9000 python cot_sample.py --model $M --data $D/data/gsm_train.jsonl --n 8 --temperature 0.8 --out $W/tP_train.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3000 python cot_sample.py --model $M --data $D/data/gsm_test.jsonl --n 8 --temperature 0.8 --out $W/tP_test.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 1800 python cot_sample.py --model $M --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/tP_test_greedy.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
python strong_wrong_sibs.py $W/tP_train.jsonl $D/data/gsm_train.jsonl $D/data/sib_pool.jsonl $W/sib_wrong.jsonl | tee $W/wrong.txt
timeout 3000 python cot_sample.py --model $M --data $W/sib_wrong.jsonl --n 8 --temperature 0.8 --out $W/tP_sib.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q -r $W/* $C/out/strong/tP/ > /dev/null 2>&1
[ -s $W/tP_sib.jsonl ] && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/strong/tP/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
