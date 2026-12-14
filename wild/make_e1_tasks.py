# Task list of the E1 / E4 bucket queue (Claude for Liang Yue, 12 Dec 2026).
# Order = priority: workers take the first ready task. Usage: python make_e1_tasks.py > e1_queue_tasks.json
import json

M = {"base": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", ""), "dsr": ("agentica-org/DeepScaleR-1.5B-Preview", ""),
     "prorl1": ("nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "v1"), "prorl2": ("nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", ""),
     "deepmath": ("zwhe99/DeepMath-1.5B", "")}
F_SH = {"base": 16, "deepmath": 12, "dsr": 8, "prorl1": 8, "prorl2": 8}; C_SH = 4; W1_SH = 32; E1_SH = 24
STU = "--n 16 --temperature 0.6 --top_p 0.95 --cap 32768 --seed 0 --keep_text 1 --chunk 50"
G128 = "--model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --tag base128 --n 128 --temperature 1.0 --top_p 1.0 --cap 32768 --seed 0 --keep_text 0 --chunk 150"


def mod(t):
    m, r = M[t]; return f"--model {m}" + (f" --revision {r}" if r else "") + f" --tag {t}"


T = [{"name": "data", "gpus": 0, "cmd": "python e1_data.py", "inputs": ["w1_sub.jsonl"],
      "outputs": ["e1_sub.jsonl", "e1_ctrl.jsonl", "e1_data_info.json", "deepmath_overlap.json"], "deps": [], "timeout": 3600},
     {"name": "checker", "gpus": 4, "cmd": "bash e1_checker.sh", "inputs": ["e1_sub.jsonl"],
      "outputs": ["v1.jsonl", "v2.jsonl", "F.json", "A.json", "F_stats.json"], "deps": ["data"], "timeout": 25200}]
F = []
for t in ("base", "deepmath", "dsr", "prorl1", "prorl2"):
    for k in range(F_SH[t]):
        n = f"F_{t}_{k}"; F.append(n)
        T.append({"name": n, "gpus": 1, "cmd": f"python wild_gen.py sample --data e1_sub.jsonl --only F.json --skip e1_ctrl.jsonl --shard {k}/{F_SH[t]} "
                  f"{mod(t)} {STU} --out s_{n}.jsonl", "inputs": ["e1_sub.jsonl", "F.json", "e1_ctrl.jsonl"],
                  "outputs": [f"s_{n}.jsonl", f"s_{n}.texts.jsonl.gz"], "deps": ["checker"], "timeout": 14400})
CT = []
for t in ("base", "deepmath", "dsr", "prorl1", "prorl2"):
    for k in range(C_SH):
        n = f"ctrl_{t}_{k}"; CT.append(n)
        T.append({"name": n, "gpus": 1, "cmd": f"python wild_gen.py sample --data e1_ctrl.jsonl --shard {k}/{C_SH} {mod(t)} {STU} --out s_{n}.jsonl",
                  "inputs": ["e1_ctrl.jsonl"], "outputs": [f"s_{n}.jsonl", f"s_{n}.texts.jsonl.gz"], "deps": ["data"], "timeout": 14400})
S = [f"s_{n}.jsonl" for n in CT + F]
T.append({"name": "e1_classify", "gpus": 0, "cmd": f"python wild_merge.py merged.jsonl {' '.join(S)} && python wild_gen.py classify --data e1_sub.jsonl "
          f"--verify v1.jsonl,v2.jsonl --samples merged.jsonl --base base --out wild_counts.jsonl && python e1_ids.py wild_counts.jsonl e4_e1_ids.json",
          "inputs": ["e1_sub.jsonl", "v1.jsonl", "v2.jsonl"] + S, "outputs": ["wild_counts.jsonl", "e4_e1_ids.json"],
          "deps": ["checker"] + CT + F, "timeout": 10800})
E = []
for k in range(E1_SH):
    n = f"e4e1_{k}"; E.append(n)
    T.append({"name": n, "gpus": 1, "cmd": f"python wild_gen.py sample --data e1_sub.jsonl --only e4_e1_ids.json --shard {k}/{E1_SH} {G128} --out s_{n}.jsonl",
              "inputs": ["e1_sub.jsonl", "e4_e1_ids.json"], "outputs": [f"s_{n}.jsonl"], "deps": ["e1_classify"], "timeout": 14400})
T.append({"name": "e4e1_count", "gpus": 0, "cmd": f"python e4_count.py --data e1_sub.jsonl --samples {','.join('s_' + n + '.jsonl' for n in E)} --out e4e1_counts.jsonl",
          "inputs": ["e1_sub.jsonl"] + [f"s_{n}.jsonl" for n in E], "outputs": ["e4e1_counts.jsonl"], "deps": E, "timeout": 7200})
W = []
for k in range(W1_SH):
    n = f"e4w1_{k}"; W.append(n)
    T.append({"name": n, "gpus": 1, "cmd": f"python wild_gen.py sample --data w1_sub.jsonl --only e4_w1_ids.json --shard {k}/{W1_SH} {G128} --out s_{n}.jsonl",
              "inputs": ["w1_sub.jsonl", "e4_w1_ids.json"], "outputs": [f"s_{n}.jsonl"], "deps": [], "timeout": 14400})
T.append({"name": "e4w1_count", "gpus": 0, "cmd": f"python e4_count.py --data w1_sub.jsonl --samples {','.join('s_' + n + '.jsonl' for n in W)} --out e4w1_counts.jsonl",
          "inputs": ["w1_sub.jsonl"] + [f"s_{n}.jsonl" for n in W], "outputs": ["e4w1_counts.jsonl"], "deps": W, "timeout": 7200})
# order = priority: data, checker, F (blocked until the checker), controls, classify, E4 on E1 keys, E4 on W1 keys, counts
order = ["data", "checker"] + F + CT + ["e1_classify"] + E + W + ["e4e1_count", "e4w1_count"]
byn = {t["name"]: t for t in T}
print(json.dumps([byn[n] for n in order], indent=0))
