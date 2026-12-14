# Task list of the E7 bucket queue: draw 3 (Claude for Liang Yue, 13 Dec 2026).
# Order = priority: workers take the first ready task. Usage: python make_e7_tasks.py > e7_queue_tasks.json
import json

M = {"base": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", ""), "dsr": ("agentica-org/DeepScaleR-1.5B-Preview", ""),
     "prorl1": ("nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "v1"), "prorl2": ("nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", ""),
     "brorl": ("nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "brorl"), "deepmath": ("zwhe99/DeepMath-1.5B", ""),
     "justrl": ("hbx/JustRL-DeepSeek-1.5B", "")}
ORDER = ("base", "deepmath", "justrl", "dsr", "prorl1", "prorl2", "brorl")
F_SH = {"base": 10, "deepmath": 8, "justrl": 8, "dsr": 6, "prorl1": 6, "prorl2": 6, "brorl": 6}
C_SH = {"base": 22, "deepmath": 18, "justrl": 18, "dsr": 14, "prorl1": 12, "prorl2": 12, "brorl": 12}; E_SH = 24
STU = "--n 16 --temperature 0.6 --top_p 0.95 --cap 32768 --seed 0 --keep_text 1 --chunk 50"
G128 = "--model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --tag base128 --n 128 --temperature 1.0 --top_p 1.0 --cap 32768 --seed 0 --keep_text 0 --chunk 150"


def mod(t):
    m, r = M[t]; return f"--model {m}" + (f" --revision {r}" if r else "") + f" --tag {t}"


T = [{"name": "data", "gpus": 0, "cmd": "python e7_data.py", "inputs": ["w1_sub.jsonl", "e1_sub.jsonl"],
      "outputs": ["e7_sub.jsonl", "e7_ctrl.jsonl", "e7_rest_ids.json", "e7_data_info.json"], "deps": [], "timeout": 3600},
     {"name": "checker", "gpus": 4, "cmd": "bash e7_checker.sh", "inputs": ["e7_sub.jsonl"],
      "outputs": ["v1.jsonl", "v2.jsonl", "F.json", "A.json", "F_stats.json"], "deps": ["data"], "timeout": 25200}]
F, CT = [], []
for t in ORDER:
    for k in range(F_SH[t]):
        n = f"F_{t}_{k}"; F.append(n)
        T.append({"name": n, "gpus": 1, "cmd": f"python wild_gen.py sample --data e7_sub.jsonl --only F.json --skip e7_ctrl.jsonl --shard {k}/{F_SH[t]} "
                  f"{mod(t)} {STU} --out s_{n}.jsonl", "inputs": ["e7_sub.jsonl", "F.json", "e7_ctrl.jsonl"],
                  "outputs": [f"s_{n}.jsonl", f"s_{n}.texts.jsonl.gz"], "deps": ["checker"], "timeout": 14400})
    for k in range(C_SH[t]):
        n = f"ctrl_{t}_{k}"; CT.append(n)
        T.append({"name": n, "gpus": 1, "cmd": f"python wild_gen.py sample --data e7_ctrl.jsonl --shard {k}/{C_SH[t]} {mod(t)} {STU} --out s_{n}.jsonl",
                  "inputs": ["e7_ctrl.jsonl"], "outputs": [f"s_{n}.jsonl", f"s_{n}.texts.jsonl.gz"], "deps": ["data"], "timeout": 14400})
S = [f"s_{n}.jsonl" for n in CT + F]
T.append({"name": "e7_classify", "gpus": 0, "cmd": f"python wild_merge.py merged.jsonl {' '.join(S)} && python wild_gen.py classify --data e7_sub.jsonl "
          f"--verify v1.jsonl,v2.jsonl --samples merged.jsonl --base base --out wild_counts.jsonl && python e7_ids.py wild_counts.jsonl e4_e7_ids.json e7_all_ids.json",
          "inputs": ["e7_sub.jsonl", "v1.jsonl", "v2.jsonl"] + S, "outputs": ["wild_counts.jsonl", "e4_e7_ids.json", "e7_all_ids.json"],
          "deps": ["checker"] + CT + F, "timeout": 10800})
T.append({"name": "e7_dapo", "gpus": 0, "cmd": "python e6_dapo.py e7_sub.jsonl wild_counts.jsonl e7_all_ids.json e7_dapo_overlap.json",
          "inputs": ["e7_sub.jsonl", "wild_counts.jsonl", "e7_all_ids.json"], "outputs": ["e7_dapo_overlap.json"], "deps": ["e7_classify"], "timeout": 3600})
E = []
for k in range(E_SH):
    n = f"e4e7_{k}"; E.append(n)
    T.append({"name": n, "gpus": 1, "cmd": f"python wild_gen.py sample --data e7_sub.jsonl --only e4_e7_ids.json --shard {k}/{E_SH} {G128} --out s_{n}.jsonl",
              "inputs": ["e7_sub.jsonl", "e4_e7_ids.json"], "outputs": [f"s_{n}.jsonl"], "deps": ["e7_classify"], "timeout": 14400})
T.append({"name": "e4e7_count", "gpus": 0, "cmd": f"python e4_count.py --data e7_sub.jsonl --samples {','.join('s_' + n + '.jsonl' for n in E)} --out e4e7_counts.jsonl",
          "inputs": ["e7_sub.jsonl"] + [f"s_{n}.jsonl" for n in E], "outputs": ["e4e7_counts.jsonl"], "deps": E, "timeout": 7200})
# order = priority: data, checker, controls (ready at once), F (after the checker), classify, DAPO overlap, the 128-sample pass, its count
order = ["data", "checker"] + CT + F + ["e7_classify", "e7_dapo"] + E + ["e4e7_count"]
byn = {t["name"]: t for t in T}
print(json.dumps([byn[n] for n in order], indent=0))
