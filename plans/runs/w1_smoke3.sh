# smoke test 2 (Claude for Liang, 4 Dec 2026): GRPO with vLLM rollouts, 6 steps, beta 0.04, Qwen2.5-1.5B and Phi-4-mini
cd $D/code
python - <<'PY'
import json
rows = [json.loads(l) for l in open("/opt/cot/data/gsm_train.jsonl")]
with open("/opt/cot/data/smoke_gold.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(dict(idx=r["idx"], question=r["question"], label=r["gold"], gold=r["gold"])) + "\n")
PY
O=$D/out/smoke3; mkdir -p $O
timeout 2400 python cot_grpo.py --student Qwen/Qwen2.5-1.5B-Instruct --data $D/data/smoke_gold.jsonl --out $O/q15 --steps 6 --ck_steps 6 --batch 64 --micro 8 2>&1 | grep -v -i warn | tail -6
timeout 2400 python cot_grpo.py --student microsoft/Phi-4-mini-instruct --data $D/data/smoke_gold.jsonl --out $O/phi --steps 4 --ck_steps 4 --batch 64 --micro 2 --vllm_mem 0.30 2>&1 | grep -v -i warn | tail -6
gcloud storage cp -q -r $O $C/out/ && echo "uploaded smoke3"
