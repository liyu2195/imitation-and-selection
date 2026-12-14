# Bucket task queue for W1 on single-GPU machines (Claude for Liang Yue, 12 Dec 2026). Runs on each worker VM.
# The queue lives under <root>/queue/: tasks.json (ordered list), claims/<task>.a<k> (create-only), done/<task> (written after the task's
# outputs are uploaded; holds the return code). A task is taken when it has no done marker, every task it depends on is done with rc 0, and
# it has no claim younger than its time limit plus 20 minutes (a spot machine stopped mid-task leaves an old claim; the next attempt
# claims <task>.a<k+1>). Inputs are copied from <root> before the task runs; outputs are copied to <root> after it ends.
# Usage: python wild_queue.py --root gs://.../wild/w1 --idle_max 14400
import argparse, calendar, json, os, socket, subprocess, sys, time

def log(*x): print(f"[{time.strftime('%H:%M:%S', time.gmtime())}]", *x, flush=True)

def sh(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)

def ls(prefix):
    r = sh(["gcloud", "storage", "ls", "-l", prefix])
    out = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-1].startswith("gs://"):
            out[parts[-1].rsplit("/", 1)[-1]] = parts[1]   # name -> ISO time
    return out

def iso2t(s):
    try: return calendar.timegm(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S"))
    except Exception: return 0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--idle_max", type=int, default=14400)
    a = ap.parse_args(); Q = a.root.rstrip("/") + "/queue"; me = socket.gethostname()
    idle0 = time.time()
    while True:
        r = sh(["gcloud", "storage", "cat", Q + "/tasks.json"])
        if r.returncode != 0: log("no tasks.json"); time.sleep(60); continue
        tasks = json.loads(r.stdout)
        dn = ls(Q + "/done/"); claims = ls(Q + "/claims/")
        rc = {k.split("__rc")[0]: k.split("__rc")[1] for k in dn if "__rc" in k}   # done markers are named <task>__rc<return code>
        done = set(rc)
        if all(t["name"] in done for t in tasks): log("all tasks done"); return
        took = None
        for t in tasks:
            n = t["name"]
            if n in done: continue
            if any(rc.get(d) != "0" for d in t.get("deps", [])): continue
            mine = sorted((k for k in claims if k.startswith(n + ".a")), key=lambda k: int(k.rsplit(".a", 1)[1]))
            if mine:
                age = time.time() - iso2t(claims[mine[-1]])
                if age < t.get("timeout", 7200) + 1200: continue
                att = int(mine[-1].rsplit(".a", 1)[1]) + 1
                if att > 3: continue
            else:
                att = 1
            with open("claim.txt", "w") as f: f.write(f"{me} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
            c = sh(["gcloud", "storage", "cp", "--if-generation-match=0", "claim.txt", f"{Q}/claims/{n}.a{att}"])
            if c.returncode == 0: took = t; break
        if took is None:
            busy = [t["name"] for t in tasks if t["name"] not in done and any(
                k.startswith(t["name"] + ".a") and time.time() - iso2t(v) < t.get("timeout", 7200) + 1200 for k, v in claims.items())]
            if not busy: log("nothing runnable and nothing in progress"); return
            if time.time() - idle0 > a.idle_max: log("idle limit reached"); return
            time.sleep(60); continue
        idle0 = time.time(); n = took["name"]; log(f"took {n} (attempt {att})")
        for f in took.get("inputs", []):
            sh(["gcloud", "storage", "cp", "-q", f"{a.root}/{f}", "."])
        t0 = time.time()
        with open(f"task_{n}.log", "w") as lf:
            p = subprocess.run(f"timeout {took.get('timeout', 7200)} {took['cmd']}", shell=True, stdout=lf, stderr=subprocess.STDOUT)
        for f in took.get("outputs", []) + [f"task_{n}.log"]:
            if os.path.exists(f): sh(["gcloud", "storage", "cp", "-q", f, f"{a.root}/" if not f.startswith("task_") else f"{Q}/logs/"])
        with open("done.txt", "w") as f: f.write(f"{p.returncode} {me} {round(time.time() - t0)}s\n")
        sh(["gcloud", "storage", "cp", "-q", "done.txt", f"{Q}/done/{n}__rc{p.returncode}"])
        log(f"{n} rc {p.returncode} in {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
