# Compute summary from the stored runs (Claude for Liang Yue, 6 Dec 2026): completed runs per benchmark and the training time their logs
# record (last "sec" of grpo/train_log.jsonl for RL; last "t" of every other train_log.jsonl, one per fine-tuning pass). Sampling,
# evaluation and model loading are not logged. Usage: python3 code/paper_compute.py --out paper/res/compute.json
import argparse, glob, json, os, re
def pipeline_run(name):
    """Runs of the distill-then-RL pipeline: the ms_ runs, the seed-1 and seed-2 distilled students and gold-label RL runs, and the redrawn samples."""
    return re.search(r"^ms_|_dsftQfull_s[12]$|steps450_s[12]$|^q15_untrained_redraw_", name) is not None
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); out = {}
    for name, roots in (("gsm", ["res/runs"]), ("math", ["res/m2runs"]), ("code", ["res/cruns"])):
        n = logged = 0; sec = 0.0; longest = 0.0
        for rd in sorted(x for root in roots for x in glob.glob(os.path.join(root, "*"))):
            if not os.path.exists(os.path.join(rd, "RUN.done")): continue
            if "grpo2full" in os.path.basename(rd): continue   # runs not used in the paper
            if pipeline_run(os.path.basename(rd)): continue    # the paper counts the randomized panel; the pipeline runs are reported apart
            n += 1; s = 0.0; found = False
            for f in sorted(glob.glob(os.path.join(rd, "**", "train_log.jsonl"), recursive=True)):
                last = None
                for l in open(f):
                    if l.strip(): last = l
                if last:
                    d = json.loads(last); v = d.get("sec", d.get("t"))
                    if v is not None: s += float(v); found = True
            logged += found; sec += s; longest = max(longest, s)
        out[name] = dict(runs=n, runs_with_training_log=logged, training_hours=round(sec / 3600, 1), longest_run_hours=round(longest / 3600, 1))
    out["all"] = dict(runs=sum(v["runs"] for v in out.values()), runs_with_training_log=sum(v["runs_with_training_log"] for v in out.values()),
                      training_hours=round(sum(v["training_hours"] for v in out.values()), 1), longest_run_hours=max(v["longest_run_hours"] for v in out.values()))
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out))
if __name__ == "__main__":
    main()
