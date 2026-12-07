# MATH v2 run plans (Claude for Liang, 5 Dec 2026): the GSM8K plan for the same student / file / learner (gen_plans.py), moved to the
# MATH v2 battery: labels, held-out siblings and outputs under <bucket>/acl_st/cot/math2/, MATH data from .../math/data, local files in
# $D/m2data and $D/out/m2runs, 1,024-token replies. Round-1 RS samples come from the shared per-student file math2/samples/<st>_r1.jsonl.gz
# (8 untrained tries, T 0.8, seed 1: the same draw for every label file), so an RS run starts at training. The held-out file is waited for
# up to 90 minutes. Plan files: plans/m2_<run>.sh.  Usage: python math2_plans.py SPEC [SPEC ...]  (SPEC as in gen_plans.py)
import re, sys
import gen_plans as G

def math2_plan(*spec):
    st = spec[0]
    run, s = G.plan(*spec)
    s = s.replace("$C/labels/", "$C/math2/labels/").replace("$C/out/runs/", "$C/math2/out/runs/")
    s = s.replace("W=$D/out/runs/$R", "W=$D/out/m2runs/$R").replace("$D/data/", "$D/m2data/")
    s = s.replace("$D/m2data/gsm_test.jsonl", "$D/m2data/math_test.jsonl")
    first = s.index("\n", s.index("mkdir -p $W")) + 1
    s = s[:first] + "mkdir -p $D/m2data; gcloud storage cp -q $C/math/data/math_test.jsonl $D/m2data/ > /dev/null 2>&1\n" + s[first:]
    s = s.replace("python cot_sample.py ", "python cot_sample.py --max_tokens 1024 --max_model_len 3072 ")
    s = s.replace("python cot_grpo.py ", "python cot_grpo.py --max_new 1024 ")
    micro = "1" if st == "q14" else "2"
    s = s.replace("python cot_sft.py ", f"python cot_sft.py --max_len 1536 --micro {micro} ")
    if st == "q14":
        s = s.replace("python cot_sample.py ", "python cot_sample.py --gpu_mem 0.9 ")
        s = s.replace("timeout 9000 python cot_s", "timeout 25000 python cot_s").replace("timeout 14000 python cot_s", "timeout 25000 python cot_s")
        s = s.replace("timeout 3600 python cot_sample.py", "timeout 9000 python cot_sample.py")
    def reuse(m):
        k = m.group(1)
        shared = (f"gcloud storage cp -q $C/math2/samples/{st}_r1.jsonl.gz $W/samples_r1.jsonl.gz > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo shared samples_r1 || "
                  if k == "1" else "")
        return (f"if {shared}{{ gcloud storage cp -q $C/math2/out/runs/$R/samples_r{k}.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r{k}.jsonl.gz; }}; then echo reused samples_r{k}; else "
                + m.group(0).rstrip("\n") + "; fi\n")
    s = re.sub(r"timeout \d+ python cot_sample\.py [^\n]*--out \$W/samples_r(\d+)\.jsonl[^\n]*\n", reuse, s)
    s = s.replace("for w in $(seq 1 60); do", "for w in $(seq 1 90); do")
    s = s.replace("# run " + run, "# MATH v2 run " + run, 1)
    assert "$C/labels/" not in s and "$C/out/runs/" not in s and "$D/data/" not in s and "gsm_test" not in s
    return "m2_" + run, s

if __name__ == "__main__":
    for spec in sys.argv[1:]:
        name, s = math2_plan(*spec.split(":")); open(f"plans/{name}.sh", "w").write(s); print(name)
