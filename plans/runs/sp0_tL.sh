# strong-teacher screen, teacher tL (Llama-3.1-8B-Instruct): 8 samples on GSM8K train (with text) and test, greedy on test, and 8 samples on
# every pool sibling of its wrong parents (Claude for Liang, 6 Dec 2026). No student, no training.
cd $D/code; R=sp0_tL; W=$D/out/strong/tL; mkdir -p $W
gcloud storage ls $C/out/strong/tL/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
mkdir -p $D/models; [ -s $D/models/Llama-3.1-8B-Instruct/config.json ] || gcloud storage cp -q -r $GS/models/meta-llama/Llama-3.1-8B-Instruct $D/models/ > /dev/null 2>&1
M=$D/models/Llama-3.1-8B-Instruct
timeout 9000 python cot_sample.py --model $M --data $D/data/gsm_train.jsonl --n 8 --temperature 0.8 --out $W/tL_train.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
timeout 3000 python cot_sample.py --model $M --data $D/data/gsm_test.jsonl --n 8 --temperature 0.8 --out $W/tL_test.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 1800 python cot_sample.py --model $M --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/tL_test_greedy.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
python strong_wrong_sibs.py $W/tL_train.jsonl $D/data/gsm_train.jsonl $D/data/sib_pool.jsonl $W/sib_wrong.jsonl | tee $W/wrong.txt
timeout 3000 python cot_sample.py --model $M --data $W/sib_wrong.jsonl --n 8 --temperature 0.8 --out $W/tL_sib.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q -r $W/* $C/out/strong/tL/ > /dev/null 2>&1
[ -s $W/tL_sib.jsonl ] && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/strong/tL/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
