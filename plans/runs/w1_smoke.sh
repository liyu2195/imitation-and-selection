# pipeline smoke test (Claude for Liang, 4 Dec 2026): GRPO speed and correctness on gold labels, SFT, and vLLM sampling through an adapter
cd $D/code
python - <<'PY'
import json
rows = [json.loads(l) for l in open("/opt/cot/data/gsm_train.jsonl")]
with open("/opt/cot/data/smoke_gold.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(dict(idx=r["idx"], question=r["question"], label=r["gold"], gold=r["gold"])) + "\n")
sol = {json.loads(l)["idx"]: json.loads(l)["solution"] for l in open("/opt/cot/data/gsm_train_sol.jsonl")}
with open("/opt/cot/data/smoke_sft.jsonl", "w") as f:
    for r in rows[:256]: f.write(json.dumps(dict(idx=r["idx"], question=r["question"], target=sol[r["idx"]] + "\nThe answer is " + r["gold"] + ".")) + "\n")
with open("/opt/cot/data/smoke_test50.jsonl", "w") as f:
    for l in open("/opt/cot/data/gsm_test.jsonl").readlines()[:50]: f.write(l)
PY
M=Qwen/Qwen2.5-1.5B-Instruct; O=$D/out/smoke; mkdir -p $O
timeout 3000 python cot_grpo.py --student $M --data $D/data/smoke_gold.jsonl --out $O/grpo --steps 6 --ck_steps 6 --batch 64 --gen_chunk 256 --micro 16 2>&1 | grep -v -i warn | tail -8
timeout 1200 python cot_sft.py --student $M --train $D/data/smoke_sft.jsonl --out $O/sft --epochs 1 2>&1 | grep -v -i warn | tail -3
timeout 1200 python cot_sample.py --model $M --lora $O/sft/adapter --data $D/data/smoke_test50.jsonl --n 1 --temperature 0 --out $O/sample_lora.jsonl 2>&1 | grep -v -i warn | tail -2
timeout 1200 python cot_sample.py --model $M --lora $O/grpo/ck6 --data $D/data/smoke_test50.jsonl --n 1 --temperature 0 --out $O/sample_grpo.jsonl 2>&1 | grep -v -i warn | tail -2
gcloud storage cp -q -r $O $C/out/ && echo "uploaded smoke"
