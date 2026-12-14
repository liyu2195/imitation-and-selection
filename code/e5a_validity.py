# E5a validity (Claude for Liang Yue, 13 Dec 2026): a run finishes
# 450 steps; its mean training reward over steps 431-450 is at least 0.80; its GSM8K test greedy accuracy (ms_stats.py's test_stats: first
# answer equal to the gold by cot_common.same) is not more than 3 points below the LoRA run with the same Stage-1 model and seed.
# Usage (from the project root): python code/e5a_validity.py --out paper/res/e5a_validity.json
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import cot_common as C

R = "res/runs"
PAIRS = {"ms_q15_tQa_dsftQfull_fullrl450": "ms_q15_tQa_dsftQfull_true450", "ms_q15_tQb_dsftQfull_fullrl450": "ms_q15_tQb_dsftQfull_true450",
         "ms_q15_tQa_dsftQfull_s1_fullrl450_s1": "ms_q15_tQa_dsftQfull_s1_true450_s1",
         "ms_q15_tQb_dsftQfull_s1_fullrl450_s1": "ms_q15_tQb_dsftQfull_s1_true450_s1"}


def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None


def test_acc(run, TG):
    ev = load(f"{R}/{run}/eval_end_test.jsonl"); v = [x for i, x in ev.items() if i in TG]
    return round(100 * sum(float(C.same(a1(x), TG[x["idx"]])) for x in v) / len(v), 2) if v else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    TG = {x["idx"]: x["gold"] for x in C.load_jsonl("data/gsm_test.jsonl")}; out = {}
    for run, ref in PAIRS.items():
        tl = f"{R}/{run}/grpo/train_log.jsonl"; L = C.load_jsonl(tl) if os.path.exists(tl) else []
        last = [x["reward"] for x in L if 431 <= x["step"] <= 450]
        acc, racc = test_acc(run, TG), test_acc(ref, TG)
        steps = L[-1]["step"] if L else None; rew = round(sum(last) / len(last), 4) if last else None
        ok = steps == 450 and rew is not None and rew >= 0.80 and acc is not None and racc is not None and acc >= racc - 3
        out[run] = {"steps": steps, "reward_431_450": rew, "gsm8k_test": acc, "lora_ref": ref, "lora_gsm8k_test": racc, "valid": bool(ok)}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
