# Write one plan per training run (Claude for Liang, 4 Dec 2026). Usage: python gen_plans.py RUN_SPEC [RUN_SPEC ...]
# RUN_SPEC = <student>:<file>:<learner>[:<extra args, comma for space>]; learners: sft, dsftQ, dsftS (true distillation), rs1, rs3, grpo. Run name: <student>_<file>_<learner><tag>.
import sys, os, re
MODELS = {"q15": "Qwen/Qwen2.5-1.5B-Instruct", "q3": "Qwen/Qwen2.5-3B-Instruct", "phi": "microsoft/Phi-4-mini-instruct", "q7": "Qwen/Qwen2.5-7B-Instruct", "q14": "Qwen/Qwen2.5-14B-Instruct"}
GEN = {"q15": 256, "q3": 128, "phi": 64, "q7": 64, "q14": 32}
MICRO = {"q15": 8, "q3": 4, "phi": 2, "q7": 2, "q14": 1}
HEAD = """# run {run}: {learner} of {st} on label file {f} (Claude for Liang, 4 Dec 2026)
cd $D/code; M={model}; R={run}; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && {{ echo "$R already done"; exit 0; }}
for x in lab_{f}.jsonl sft_{f}.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
"""
EVAL = """
for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_{f}.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_{tag}_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
"""
TAIL = """
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
"""
def plan(st, f, learner, extra=""):
    tag = "" if not extra else "_" + extra.replace("--", "").replace(",", "").replace(" ", "").replace("kl_beta", "b").replace("seed", "s")
    run = f"{st}_{f}_{learner}{tag}"; model = MODELS[st]
    s = HEAD.format(run=run, learner=learner, st=st, f=f, model=model)
    if learner == "sft":
        s += "timeout 14000 python cot_sft.py --student $M --train $D/data/sft_{f}.jsonl --out $W/sft {ex} 2>&1 | grep -v -i warn | tail -3\nA=$W/sft/adapter\n".format(f=f, ex=(extra or "").replace(",", " "))
        s += EVAL.format(f=f, tag="end")
    elif re.fullmatch(r"dsft[A-Z0-9]", learner):   # true distillation: the teacher's own reasoning for each row's label (labels/dsft_*.jsonl)
        T = "t" + learner[-1]; data = f"dsft_{f}" if f != "gold" else f"dsft_gold{T}"
        s += f"gcloud storage cp -q $C/labels/{data}.jsonl $D/data/ > /dev/null 2>&1\n"
        s += "timeout 14000 python cot_sft.py --student $M --train $D/data/{d}.jsonl --out $W/sft {ex} 2>&1 | grep -v -i warn | tail -3\nA=$W/sft/adapter\n".format(d=data, ex=(extra or "").replace(",", " "))
        s += EVAL.format(f=f, tag="end")
    elif re.fullmatch(r"rs\d+(ft|fs)?", learner):   # iterated rejection sampling, any number of rounds; ft: each row keeps its first accepted
        # reply (frozen traces, new rows still admitted); fs: only rows accepted in round 1 are kept (frozen set, their replies still resampled)
        mm = re.fullmatch(r"rs(\d+)(ft|fs)?", learner); rounds = int(mm.group(1)); samples = []
        fz = {"ft": " --keep first", "fs": " --freeze_set 1"}.get(mm.group(2) or "", "")
        sd = int(extra.split("--seed,")[1].split(",")[0]) if extra and "--seed," in extra else 0   # replicate seed: sampling seeds 100*sd + round, SFT seed sd
        for k in range(1, rounds + 1):
            lora = f"--lora $W/r{k-1}/adapter" if k > 1 else ""
            s += f"timeout 9000 python cot_sample.py --model $M {lora} --data $D/data/lab_{f}.jsonl --n 8 --temperature 0.8 --out $W/samples_r{k}.jsonl --keep_text 1 --seed {100 * sd + k} 2>&1 | grep -v -i warn | tail -1\n"
            samples.append(f"$W/samples_r{k}.jsonl")
            s += f"python cot_rs_filter.py --labels $D/data/lab_{f}.jsonl --samples {','.join(samples)} --out $W/rs_r{k}.jsonl{fz} | tee $W/heard_r{k}.json\n"
            s += f"timeout 9000 python cot_sft.py --student $M --train $W/rs_r{k}.jsonl --out $W/r{k} --seed {sd} 2>&1 | grep -v -i warn | tail -2\n"
        s += f"A=$W/r{rounds}/adapter\n" + EVAL.format(f=f, tag="end")
        s += "gzip -f $W/samples_r*.jsonl\n"
    elif learner in ("grpo", "grpo2"):
        ex = (extra or "").replace(",", " ")
        if learner == "grpo2":   # v2 (4 Dec ~10:00Z, after GRPO v1 collapsed near step 50): full-distribution rollouts (T 1, top-p 1) and truncated importance weights
            for k, v in (("--temperature", "1.0"), ("--top_p", "1.0"), ("--tis_cap", "2")):
                if k not in ex: ex += f" {k} {v}"
        steps = 150
        for tok in ex.split():
            pass
        if "--steps" in ex: steps = int(ex.split("--steps")[1].split()[0])
        mid = steps // 2 if steps < 100 else (150 if steps > 150 else 100)
        s += f"STEPS={steps}; MID={mid}\n"
        if "--ck_steps" not in ex:
            ex += f" --ck_steps {mid},{steps}" if learner == "grpo" else " --ck_steps " + ",".join(str(x) for x in range(25, steps + 1, 25))
        s += "mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/out/runs/$R/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!\n"
        s += f"timeout 34000 python cot_grpo.py --student $M --data $D/data/lab_{f}.jsonl --out $W/grpo --gen_chunk {GEN[st]} --micro {MICRO[st]} {ex} 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4\n"
        s += "kill $LIVE 2> /dev/null\n"
        s += "A=$W/grpo/ck$STEPS\n" + EVAL.format(f=f, tag="end")
        s += "A=$W/grpo/ck$MID\n" + EVAL.format(f=f, tag="mid").replace("for set in train test heldout", "for set in train heldout")
    s += TAIL
    return run, s

if __name__ == "__main__":
    os.makedirs("plans", exist_ok=True)
    for spec in sys.argv[1:]:
        parts = spec.split(":"); run, s = plan(*parts)
        open(f"plans/{run}.sh", "w").write(s); print(run)

def chain(name, specs):
    """one machine plan that runs several run plans in turn, each in its own subshell"""
    body = f"# chain {name} (Claude for Liang, 4 Dec 2026): " + " ".join(specs) + "\n"
    for spec in specs:
        run, s = plan(*spec.split(":"))
        body += f"( {s} )\n"
    open(f"plans/{name}.sh", "w").write(body); return name

def heldout_eval(name, runs):
    """evaluate finished runs on the held-out battery (adapters fetched from the bucket), several runs per machine"""
    body = f"# held-out evaluation {name} (Claude for Liang, 4 Dec 2026): " + " ".join(runs) + "\ncd $D/code\n"
    body += "for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done\n"
    for run in runs:
        st, learner = run.split("_")[0], run.split("_")[2]
        sub = {"sft": "sft/adapter", "rs1": "r1/adapter", "rs3": "r3/adapter", "grpo": "grpo/ck150"}[learner]
        body += f"""(
R={run}; W=$D/out/runs/$R; mkdir -p $W/ad
gcloud storage ls $C/out/runs/$R/eval_end_heldout.jsonl > /dev/null 2>&1 && exit 0
gcloud storage cp -q -r "$C/out/runs/$R/{sub}/*" $W/ad/ > /dev/null 2>&1
timeout 3600 python cot_sample.py --model {MODELS[st]} --lora $W/ad --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_end_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
[ -s $W/eval_end_heldout.jsonl ] && gcloud storage cp -q $W/eval_end_heldout.jsonl $C/out/runs/$R/ && echo "$R held-out uploaded"
)
"""
    open(f"plans/{name}.sh", "w").write(body); return name
