# MATH run plans (Claude for Liang, 4 Dec 2026): the GSM8K plan for the same student / file / learner, moved to the MATH data and outputs.
# Labels and held-out battery from <bucket>/acl_st/cot/math/labels, outputs to .../math/out/runs/<run>, local files in $D/mdata and
# $D/out/mruns (so nothing can mix with a GSM8K run of the same name on the same machine), longer replies (1,024 tokens).
# Plan files are written as plans/m_<run>.sh.  Usage: python math_plans.py SPEC [SPEC ...]  (SPEC as in gen_plans.py)
import sys
import gen_plans as G

def math_plan(*spec):
    run, s = G.plan(*spec)
    s = s.replace("$C/labels/", "$C/math/labels/").replace("$C/out/runs/", "$C/math/out/runs/")
    s = s.replace("W=$D/out/runs/$R", "W=$D/out/mruns/$R").replace("$D/data/", "$D/mdata/")
    s = s.replace("$D/mdata/gsm_test.jsonl", "$D/mdata/math_test.jsonl")
    first = s.index("\n", s.index("mkdir -p $W")) + 1
    s = s[:first] + "mkdir -p $D/mdata; gcloud storage cp -q $C/math/data/math_test.jsonl $D/mdata/ > /dev/null 2>&1\n" + s[first:]
    s = s.replace("python cot_sample.py ", "python cot_sample.py --max_tokens 1024 --max_model_len 3072 ")
    s = s.replace("python cot_grpo.py ", "python cot_grpo.py --max_new 1024 ")
    s = s.replace("python cot_sft.py ", "python cot_sft.py --max_len 1536 --micro 2 ")   # long MATH targets: micro-batch 2 (OOM at 8)
    import re
    def reuse(m):   # a rerun reuses the samples a failed attempt uploaded
        k = m.group(1)
        return (f"if gcloud storage cp -q $C/math/out/runs/$R/samples_r{k}.jsonl.gz $W/ > /dev/null 2>&1; then gunzip -f $W/samples_r{k}.jsonl.gz; echo reused samples_r{k}; else "
                + m.group(0).rstrip("\n") + "; fi\n")
    s = re.sub(r"timeout \d+ python cot_sample\.py [^\n]*--out \$W/samples_r(\d+)\.jsonl[^\n]*\n", reuse, s)
    s = s.replace("# run " + run, "# MATH run " + run, 1)
    assert "$C/labels/" not in s and "$C/out/runs/" not in s and "$D/data/" not in s and "gsm_test" not in s
    return "m_" + run, s

if __name__ == "__main__":
    for spec in sys.argv[1:]:
        name, s = math_plan(*spec.split(":")); open(f"plans/{name}.sh", "w").write(s); print(name)
