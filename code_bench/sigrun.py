# Behaviour signatures of Python programs on probe calls (Claude for Liang Yue, 5 Dec 2026). Runs ONLY on the training VMs: every
# program executes in its own subprocess with a wall-clock timeout, a memory cap, no network use expected, and a scratch working folder.
# A signature is the list, over the probe calls, of repr(result) or "EXC:<exception type>" or "TIMEOUT"; two programs give the same
# answer when their signatures are equal. Usage (library): sig = signature(program_text, fn_name, probe_calls)
import json, os, resource, subprocess, sys, tempfile

RUNNER = r'''
import json, sys, signal
src = open(sys.argv[1]).read(); probes = json.load(open(sys.argv[2])); fn = sys.argv[3]
g = {"__name__": "solution"}
try:
    exec(compile(src, "solution.py", "exec"), g)
except BaseException as e:
    print(json.dumps(["LOADEXC:" + type(e).__name__] * len(probes))); sys.exit(0)
out = []
class TO(Exception): pass
def h(*a): raise TO()
signal.signal(signal.SIGALRM, h)
for p in probes:
    signal.alarm(2)
    try:
        r = eval(p, g); out.append(repr(r)[:500])
    except TO:
        out.append("TIMEOUT")
    except BaseException as e:
        out.append("EXC:" + type(e).__name__)
    finally:
        signal.alarm(0)
print(json.dumps(out))
'''

def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 ** 3, 2 * 1024 ** 3))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    os.setsid()

def signature(program, fn, probes, timeout=30):
    with tempfile.TemporaryDirectory() as d:
        p_src, p_pr, p_run = (os.path.join(d, x) for x in ("solution.py", "probes.json", "runner.py"))
        open(p_src, "w").write(program); json.dump(probes, open(p_pr, "w")); open(p_run, "w").write(RUNNER)
        try:
            r = subprocess.run([sys.executable, "-s", p_run, p_src, p_pr, fn], cwd=d, capture_output=True, text=True, timeout=timeout,   # -s with a clean environment (not -I, which would ignore PYTHONHASHSEED)
                               preexec_fn=_limits, env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"})   # fixed hash seed: set order is repeatable (5 Dec 2026)
            line = (r.stdout.strip().splitlines() or [""])[-1]
            return json.loads(line) if line.startswith("[") else ["CRASH"] * len(probes)
        except subprocess.TimeoutExpired:
            return ["TIMEOUT"] * len(probes)

def extract_code(text, fn=None):
    # the last ```python ... ``` block that defines fn, else the last block, else the whole text
    import re
    blocks = re.findall(r"```(?:python|py|Python)?[^\n]*\n(.*?)```", text or "", re.S)
    if fn:
        hit = [b for b in blocks if re.search(r"\bdef\s+" + re.escape(fn) + r"\s*\(", b)]
        if hit: return hit[-1]
    return blocks[-1] if blocks else (text or "")

# Imports a function may rely on without writing them (as in common Python judges); prepended to every candidate program.
HEADER = ("from typing import *\nimport math, collections, itertools, heapq, bisect, functools, string, re, copy\n"
          "from collections import *\nfrom heapq import *\nfrom bisect import *\n")

def sanitize(code, fn=None):
    """Keep only what defines the function: imports, function and class definitions, and module-level assignments that call none of
    the program's own functions. Drops example calls, prints, asserts and `if __name__ == "__main__":` blocks, which would otherwise
    run at load time. Parsing only (ast); nothing is executed here. A program that does not parse is returned unchanged."""
    import ast
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return code
    own = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    def calls_own(node):
        return any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in own for c in ast.walk(node))
    keep = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            keep.append(n)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None and not calls_own(n.value):
            keep.append(n)
    try:
        return ast.unparse(ast.Module(body=keep, type_ignores=[]))
    except Exception:
        return code

def prepare(text, fn):
    """Model reply -> the program that is run: the block defining fn, sanitized, after the import header."""
    return HEADER + sanitize(extract_code(text, fn), fn)

def is_crash(sig):
    return any(s.startswith(("EXC:", "LOADEXC:", "TIMEOUT", "CRASH")) for s in sig)
