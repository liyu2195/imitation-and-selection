# Two-stage plans (Claude for Liang Yue, 5 Dec 2026): one epoch of distillation of the teacher's reasoning on a label file, then 150 steps
# of strong GRPO (lr 1e-4, no KL) from that adapter on the same file. Tests whether distillation makes the student say alien labels that
# RL then reinforces. GSM8K. Usage: python chain_plans.py q15:tQa q15:tQb ...   (writes plans/<st>_<f>_dsft1grpo2_lr1e-4b0.sh)
import sys
def chain_plan(st, f):
    T = f[1]
    d = open(f"plans/{st}_{f}_dsft{T}.sh").read(); g = open(f"plans/{st}_{f}_grpo2_lr1e-4b0.sh").read()
    R0, R1, R = f"{st}_{f}_dsft{T}", f"{st}_{f}_grpo2_lr1e-4b0", f"{st}_{f}_dsft1grpo2_lr1e-4b0"
    head = d[:d.index("A=$W/sft/adapter")].replace(R0, R)
    head = head.replace(f"# run {R}: dsft{T} of {st} on label file {f} (Claude for Liang, 4 Dec 2026)",
                        f"# run {R}: one epoch of distillation (dsft{T}), then 150 steps of strong GRPO from that adapter, {st} on label file {f} (Claude for Liang, 5 Dec 2026)")
    assert "python cot_sft.py --student" in head; head = head.replace("python cot_sft.py --student", "python cot_sft.py --epochs 1 --student")
    s1 = ("A=$W/sft/adapter\n[ -s $A/adapter_config.json ] || { echo \"stage 1 failed\"; exit 1; }\n"
          "for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done\n"
          "for set in test heldout; do\n"
          "  case $set in test) DF=$D/data/gsm_test.jsonl;; heldout) DF=$D/data/heldout.jsonl;; esac\n"
          "  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_s1_$set.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1\n"
          "done\n")
    tail = g[g.index("STEPS=150; MID=100"):].replace(R1, R)
    assert "python cot_grpo.py --student" in tail; tail = tail.replace("python cot_grpo.py --student", "python cot_grpo.py --init_adapter $W/sft/adapter --student")
    return R, head + s1 + tail
if __name__ == "__main__":
    for spec in sys.argv[1:]:
        name, s = chain_plan(*spec.split(":")); open(f"plans/{name}.sh", "w").write(s); print(name)
