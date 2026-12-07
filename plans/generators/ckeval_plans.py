# Checkpoint evaluations for RL runs (Claude for Liang, 4 Dec 2026): greedy answers on the held-out siblings and on the training rows at
# each saved checkpoint, so transfer can be traced along a run and set against the movement ruler. Inference only; outputs go to
# <bucket>/acl_st/cot/out/runs/<run>/ck_evals/eval_ck<k>_<set>.jsonl (the run's own folder, beside eval_end_* and eval_mid_*);
# the job's marker is out/runs/ckeval_<name>/RUN.done. Resumable: evaluations already in the bucket are skipped.
# Usage: python ckeval_plans.py NAME RUN:K1,K2,... [RUN:K...]   -> plans/ckeval_NAME.sh
import sys
import gen_plans as G

def ckeval_plan(name, specs):
    st = specs[0][0].split("_")[0]; model = G.MODELS[st]
    assert all(r.split("_")[0] == st for r, _ in specs), "one student per job"
    s = (f"# checkpoint evaluations {name}: " + " ".join(f"{r}@{','.join(map(str, ks))}" for r, ks in specs) + " (Claude for Liang, 4 Dec 2026)\n"
         f"cd $D/code; M={model}; R=ckeval_{name}; W=$D/out/runs/$R; mkdir -p $W $D/adapters\n"
         "for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done\n"
         "ALL=1\n")
    for run, ks in specs:
        f = run.split("_")[1]
        s += f"SRC={run}; gcloud storage cp -q $C/labels/lab_{f}.jsonl $D/data/ > /dev/null 2>&1; mkdir -p $W/$SRC\n"
        s += f"gcloud storage cp -q \"$C/out/runs/$SRC/ck_evals/*\" $W/$SRC/ > /dev/null 2>&1\n"
        for k in ks:
            s += (f"for set in heldout train; do\n"
                  f"  O=$W/$SRC/eval_ck{k}_$set.jsonl; [ -s $O ] && continue\n"
                  f"  A=$D/adapters/${{SRC}}_ck{k}; mkdir -p $A; [ -s $A/adapter_config.json ] || gcloud storage cp -q \"$C/out/runs/$SRC/grpo/ck{k}/*\" $A/ > /dev/null 2>&1\n"
                  f"  case $set in train) DF=$D/data/lab_{f}.jsonl;; heldout) DF=$D/data/heldout.jsonl;; esac\n"
                  f"  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $O --keep_text 0 2>&1 | grep -v -i warn | tail -1\n"
                  f"  [ -s $O ] && gcloud storage cp -q $O $C/out/runs/$SRC/ck_evals/ > /dev/null 2>&1 || ALL=0\n"
                  f"done\n")
    s += ("if [ $ALL = 1 ]; then echo \"done $(date -u) on $HOSTNAME\" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo \"$R uploaded\"\n"
          "else echo \"failed $(date -u) on $HOSTNAME\" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo \"$R FAILED\"; fi\n")
    return s

if __name__ == "__main__":
    name = sys.argv[1]
    specs = [(x.split(":")[0], [int(k) for k in x.split(":")[1].split(",")]) for x in sys.argv[2:]]
    open(f"plans/ckeval_{name}.sh", "w").write(ckeval_plan(name, specs)); print(f"ckeval_{name}")
