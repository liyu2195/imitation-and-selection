# Task list of the E6 bucket queue (Claude for Liang Yue, 13 Dec 2026): BroRL and
# JustRL, 16 samples each on E1's 493 verified keys and 256 correct controls (e6_items.json), exactly E1's student settings; DAPO overlap;
# classification with E1's checker answers. Usage: python make_e6_tasks.py > e6_queue_tasks.json
import json

C = "gs://YOUR_BUCKET/cot/wild/e1"
M = {"brorl": ("nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "brorl"), "justrl": ("hbx/JustRL-DeepSeek-1.5B", "")}
SH = 6
STU = "--n 16 --temperature 0.6 --top_p 0.95 --cap 32768 --seed 0 --keep_text 1 --chunk 50"
T, S = [], []
for t, (m, r) in M.items():
    for k in range(SH):
        n = f"e6_{t}_{k}"; S.append(f"s_{n}.jsonl")
        T.append({"name": n, "gpus": 1, "cmd": f"python wild_gen.py sample --data e1_sub.jsonl --only e6_items.json --shard {k}/{SH} --model {m}"
                  + (f" --revision {r}" if r else "") + f" --tag {t} {STU} --out s_{n}.jsonl",
                  "inputs": ["e1_sub.jsonl", "e6_items.json"], "outputs": [f"s_{n}.jsonl", f"s_{n}.texts.jsonl.gz"], "deps": [], "timeout": 14400})
T.append({"name": "e6_dapo", "gpus": 0, "cmd": "python e6_dapo.py e1_sub.jsonl wild_counts.jsonl e6_verified_ids.json e6_dapo_overlap.json",
          "inputs": ["e1_sub.jsonl", "wild_counts.jsonl", "e6_verified_ids.json"], "outputs": ["e6_dapo_overlap.json"], "deps": [], "timeout": 3600})
base = [f"s_F_base_{k}.jsonl" for k in range(16)] + [f"s_ctrl_base_{k}.jsonl" for k in range(4)]
T.append({"name": "e6_classify", "gpus": 0,
          "cmd": " && ".join([f"gcloud storage cp -q {' '.join(C + '/' + b for b in base)} ." ,
                              f"python wild_merge.py merged.jsonl {' '.join(S + base)}",
                              "python wild_gen.py classify --data e1_sub.jsonl --verify v1.jsonl,v2.jsonl --samples merged.jsonl --base base --out e6_counts.jsonl"]),
          "inputs": ["e1_sub.jsonl", "v1.jsonl", "v2.jsonl"] + S, "outputs": ["e6_counts.jsonl"], "deps": [t["name"] for t in T if t["name"].startswith("e6_b") or t["name"].startswith("e6_j")], "timeout": 7200})
print(json.dumps(T, indent=0))
