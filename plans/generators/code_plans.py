# Plans for the code benchmark (Claude for Liang, 5 Dec 2026): the math plans of gen_plans.py with COT_TASK=code (code prompt, answers are
# behaviour signatures, code/sigrun.py), the code label folder (<bucket>/acl_st/cot/code/labels/), its outputs (code/out/runs/) and the
# held-out test problems (test.jsonl). Learners: rs1, rs3, grpo2 (strong RL), dsftQ / dsftS (the teacher's own program for each label).
import re
import gen_plans as G
def code_plan(*spec):
    st = spec[0]; run, s = G.plan(*spec)
    s = s.replace("$C/labels/", "$C/code/labels/").replace("$C/out/runs/", "$C/code/out/runs/")
    s = s.replace("W=$D/out/runs/$R", "W=$D/out/cruns/$R").replace("$D/data/", "$D/cdata/")
    s = s.replace("$D/cdata/gsm_test.jsonl", "$D/cdata/test.jsonl")
    first = s.index("\n", s.index("mkdir -p $W")) + 1
    s = s[:first] + "export COT_TASK=code; mkdir -p $D/cdata; gcloud storage cp -q $C/code/labels/test.jsonl $D/cdata/ > /dev/null 2>&1\n" + s[first:]
    s = s.replace("python cot_sample.py ", "python cot_sample.py --max_tokens 1024 --max_model_len 3072 ")
    s = s.replace("python cot_grpo.py ", "python cot_grpo.py --max_new 1024 ")
    s = s.replace("python cot_sft.py ", f"python cot_sft.py --max_len 2048 --micro {1 if st == 'q7' else 2} ")   # micro 8 ran out of memory at 2,048 tokens (smoke test)
    def reuse(m):   # round-1 samples of the untrained student do not depend on the label file: share them across files (as MATH v2)
        k = m.group(1); cmd = m.group(0).rstrip("\n")
        shared = (f"gcloud storage cp -q $C/code/samples/{st}_r1.jsonl.gz $W/samples_r1.jsonl.gz > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo shared samples_r1 || "
                  if k == "1" else "")
        publish = (f"; [ -s $W/samples_r1.jsonl ] && gzip -c $W/samples_r1.jsonl > $W/_s1.gz && gcloud storage cp -q $W/_s1.gz $C/code/samples/{st}_r1.jsonl.gz > /dev/null 2>&1; rm -f $W/_s1.gz"
                   if k == "1" else "")
        return (f"if {shared}{{ gcloud storage cp -q $C/code/out/runs/$R/samples_r{k}.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r{k}.jsonl.gz; }}; then echo reused samples_r{k}; else "
                + cmd + publish + "; fi\n")
    s = re.sub(r"timeout \d+ python cot_sample\.py [^\n]*--out \$W/samples_r(\d+)\.jsonl[^\n]*\n", reuse, s)
    s = s.replace("# run ", "# code benchmark run ", 1)
    return "c_" + run, s
MODELS = {"q15": "Qwen/Qwen2.5-1.5B-Instruct", "q3": "Qwen/Qwen2.5-3B-Instruct", "q7": "Qwen/Qwen2.5-7B-Instruct", "phi": "microsoft/Phi-4-mini-instruct"}
def code_rl_plan(st, f, steps=150, mid=100, tag="", reward="exact", init=""):
    """Strong-setting GRPO on a code label file (lr 1e-4, no KL), from the MATH v2 RL plan (5 Dec 2026). tag: run-name suffix."""
    s = open("plans/m2_q3_tQa_grpo2_lr1e-4b0.sh").read()
    s = s.replace("# MATH v2 run q3_tQa_grpo2_lr1e-4b0: grpo2 of q3 on label file tQa (Claude for Liang, 4 Dec 2026)",
                  f"# code benchmark run {st}_{f}_grpo2_lr1e-4b0{tag}: strong GRPO of {st} on label file {f}, {steps} steps (Claude for Liang, 5 Dec 2026)")
    s = s.replace("M=Qwen/Qwen2.5-3B-Instruct", f"M={MODELS[st]}").replace("R=q3_tQa_grpo2_lr1e-4b0", f"R={st}_{f}_grpo2_lr1e-4b0{tag}")
    s = s.replace("W=$D/out/m2runs/$R", "W=$D/out/cruns/$R").replace("$D/m2data", "$D/cdata").replace("$C/math2/labels/", "$C/code/labels/")
    s = s.replace("$C/math2/out/runs/", "$C/code/out/runs/").replace("lab_tQa", f"lab_{f}").replace("sft_tQa", f"sft_{f}")
    s = s.replace("gcloud storage cp -q $C/math/data/math_test.jsonl $D/cdata/ > /dev/null 2>&1",
                  "export COT_TASK=code; gcloud storage cp -q $C/code/labels/test.jsonl $D/cdata/ > /dev/null 2>&1").replace("$D/cdata/math_test.jsonl", "$D/cdata/test.jsonl")
    s = s.replace("STEPS=150; MID=100", f"STEPS={steps}; MID={mid}")
    cks = ",".join(str(x) for x in range(25, steps + 1, 25)) if steps >= 25 else f"{steps // 2},{steps}"
    s = s.replace("--ck_steps 25,50,75,100,125,150", f"--steps {steps} --ck_steps {cks}")
    if reward == "frac":   # partial credit: share of probes on which the rollout agrees with the label (cot_grpo --reward frac)
        assert "python cot_grpo.py " in s
        s = s.replace("python cot_grpo.py ", f"python cot_grpo.py --reward frac --label_sigs $D/cdata/labsig_{f}.jsonl ", 1)
        s = s.replace(f"for x in lab_{f}.jsonl", f"for x in labsig_{f}.jsonl lab_{f}.jsonl", 1); assert f"labsig_{f}.jsonl lab_{f}.jsonl" in s
    if init:   # second stage of a chain: start from another run's adapter (LoRA weights; AdamW starts fresh)
        s = s.replace("python cot_grpo.py ", f"python cot_grpo.py --init_adapter $W/init_adapter ", 1)
        s = s.replace("\ntimeout ", f"\nmkdir -p $W/init_adapter; gcloud storage cp -q -r \"{init}/*\" $W/init_adapter/ > /dev/null 2>&1; [ -s $W/init_adapter/adapter_config.json ] || {{ echo \"init adapter missing\"; exit 1; }}\ntimeout ", 1)
    assert "math" not in s.replace("# code benchmark", ""), s
    return f"c_{st}_{f}_grpo2_lr1e-4b0{tag}", s
if __name__ == "__main__":
    import sys
    for spec in sys.argv[1:]:
        p = spec.split(":"); name, s = code_plan(*p[:3], *(p[3:] or []))
        open(f"plans/{name}.sh", "w").write(s); print(name)
