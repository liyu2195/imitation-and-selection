# wave 1: held-out siblings, shard 1/4 of the training problems, written and checked by Qwen/Qwen2.5-14B-Instruct
cd $D/code
timeout 18000 python cot_sib.py --model Qwen/Qwen2.5-14B-Instruct --data $D/data/gsm_train.jsonl --raw $D/data/gsm_train_sol.jsonl --k 3 --shard 1/4 --out $D/out/sib_1.jsonl 2>&1 | grep -v -i warn | tail -4
[ -s $D/out/sib_1.jsonl ] && gcloud storage cp -q $D/out/sib_1.jsonl $C/out/siblings/ && echo "uploaded siblings 1"
