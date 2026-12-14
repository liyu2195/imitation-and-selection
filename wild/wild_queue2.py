# Bucket task queue for E1 / E4 (Claude for Liang Yue, 12 Dec 2026): wild_queue.py with GPU classes. Runs on each worker VM.
# The queue lives under <root>/queue/: tasks.json (ordered list), claims/<task>.a<k> (create-only), done/<task>__rc<code> (written after
# the task's outputs are uploaded). A task has "gpus": 1 (default; one GPU), 4 (all four GPUs of one machine) or 0 (CPU only, any
# worker). A worker started with --gpus N takes tasks of class N or 0. A task is taken when it has no done marker, every task it depends
# on is done with rc 0, and it has no claim younger than its time limit plus 20 minutes (a stopped machine leaves an old claim; the next
# attempt claims <task>.a<k+1>, at most 3 attempts). A --gpus 4 worker ends when every class-4 task is done; other workers end when
# every task is done, when nothing left can ever run (each unfinished task waits on a failed one), or after --idle_max seconds idle.
# Usage: python wild_queue2.py --root gs://.../wild/e1 --gpus 1 --idle_max 10800
import argparse, calendar, json, os, socket, subprocess, time


def log(*x): print(f"[{time.strftime('%H:%M:%S', time.gmtime())}]", *x, flush=True)
def sh(args, **kw): return subprocess.run(args, capture_output=True, text=True, **kw)


def ls(prefix):
    r = sh(["gcloud", "storage", "ls", "-l", prefix]); out = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-1].startswith("gs://"): out[parts[-1].rsplit("/", 1)[-1]] = parts[1]
    return out


def iso2t(s):
    try: return calendar.timegm(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S"))
    except Exception: return 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--idle_max", type=int, default=10800)
    a = ap.parse_args(); Q = a.root.rstrip("/") + "/queue"; me = socket.gethostname() + f"_g{os.environ.get('CUDA_VISIBLE_DEVICES', '')}"
    idle0 = time.time()
    while True:
        r = sh(["gcloud", "storage", "cat", Q + "/tasks.json"])
        if r.returncode != 0: log("no tasks.json"); time.sleep(60); continue
        tasks = json.loads(r.stdout); byname = {t["name"]: t for t in tasks}
        dn = ls(Q + "/done/"); claims = ls(Q + "/claims/")
        rc = {k.split("__rc")[0]: k.split("__rc")[1] for k in dn if "__rc" in k}
        done = set(rc)
        mine = lambda t: t.get("gpus", 1) in (a.gpus, 0)
        if a.gpus == 4 and all(t["name"] in done for t in tasks if t.get("gpus", 1) == 4): log("every 4-GPU task done"); return
        if all(t["name"] in done for t in tasks): log("all tasks done"); return
        failed = {n for n, c in rc.items() if c != "0"}
        def blocked(n, seen=()):
            if n in failed: return True
            if n in seen or n not in byname: return False
            return any(blocked(d, seen + (n,)) for d in byname[n].get("deps", []) if d not in done or d in failed)
        took = None
        for t in tasks:
            n = t["name"]
            if n in done or not mine(t): continue
            if any(rc.get(d) != "0" for d in t.get("deps", [])): continue
            cl = sorted((k for k in claims if k.startswith(n + ".a")), key=lambda k: int(k.rsplit(".a", 1)[1]))
            if cl:
                if time.time() - iso2t(claims[cl[-1]]) < t.get("timeout", 7200) + 1200: continue
                att = int(cl[-1].rsplit(".a", 1)[1]) + 1
                if att > 3: continue
            else:
                att = 1
            with open("claim.txt", "w") as f: f.write(f"{me} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
            c = sh(["gcloud", "storage", "cp", "--if-generation-match=0", "claim.txt", f"{Q}/claims/{n}.a{att}"])
            if c.returncode == 0: took = t; break
        if took is None:
            live = [t["name"] for t in tasks if t["name"] not in done and any(
                k.startswith(t["name"] + ".a") and time.time() - iso2t(v) < t.get("timeout", 7200) + 1200 for k, v in claims.items())]
            possible = [t["name"] for t in tasks if t["name"] not in done and mine(t) and not blocked(t["name"])]
            if not possible and not live: log("nothing left that can run"); return
            if time.time() - idle0 > a.idle_max: log("idle limit reached"); return
            time.sleep(60); continue
        n = took["name"]; log(f"took {n} (attempt {att})")
        for f in took.get("inputs", []): sh(["gcloud", "storage", "cp", "-q", f"{a.root}/{f}", "."])
        t0 = time.time()
        with open(f"task_{n}.log", "w") as lf:
            p = subprocess.run(f"timeout {took.get('timeout', 7200)} {took['cmd']}", shell=True, stdout=lf, stderr=subprocess.STDOUT)
        for f in took.get("outputs", []) + [f"task_{n}.log"]:
            if os.path.exists(f): sh(["gcloud", "storage", "cp", "-q", f, f"{a.root}/" if not f.startswith("task_") else f"{Q}/logs/"])
        with open("done.txt", "w") as f: f.write(f"{p.returncode} {me} {round(time.time() - t0)}s\n")
        sh(["gcloud", "storage", "cp", "-q", "done.txt", f"{Q}/done/{n}__rc{p.returncode}"])
        log(f"{n} rc {p.returncode} in {time.time() - t0:.0f}s"); idle0 = time.time()


if __name__ == "__main__":
    main()
