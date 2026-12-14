# Task list of the E8 bucket queue (Claude for Liang Yue, 13 Dec 2026): seven
# models, 32 fresh samples each on every multiple-choice item with and without its options (e8_items.jsonl), E1's student settings with
# seed 1. Usage: python make_e8_tasks.py > e8_queue_tasks.json
import json

M = {"prorl2": ("nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", ""), "brorl": ("nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "brorl"),
     "deepmath": ("zwhe99/DeepMath-1.5B", ""), "base": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", ""), "justrl": ("hbx/JustRL-DeepSeek-1.5B", ""),
     "prorl1": ("nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "v1"), "dsr": ("agentica-org/DeepScaleR-1.5B-Preview", "")}
STU = "--n 32 --temperature 0.6 --top_p 0.95 --cap 32768 --seed 1 --keep_text 1 --chunk 40"
T = []
for t, (m, r) in M.items():
    T.append({"name": f"e8_{t}", "gpus": 1, "cmd": f"python wild_gen.py sample --data e8_items.jsonl --shard 0/1 --model {m}" + (f" --revision {r}" if r else "")
              + f" --tag {t} {STU} --out s_e8_{t}.jsonl", "inputs": ["e8_items.jsonl"], "outputs": [f"s_e8_{t}.jsonl", f"s_e8_{t}.texts.jsonl.gz"],
              "deps": [], "timeout": 14400})
print(json.dumps(T, indent=0))
