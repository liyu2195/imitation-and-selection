"""Verify the extracted arXiv v1 data release against the paper's source checkout."""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath


# Values from Appendix G and its compute table.
BENCHMARKS = {
    "res/runs": ("GSM8K", "gsm", 365, 306, 483.3, 7.6),
    "res/m2runs": ("MATH", "math", 73, 25, 71.4, 7.0),
    "res/cruns": ("code", "code", 99, 60, 100.5, 4.1),
}
DATA_DIRECTORIES = ("code_bench/labels", "data", "labels", "labels_strong", "math", "math2", "out", "res")
METADATA = ("runs.jsonl", "compute.json", "files.sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local_file(root, name):
    """Accept only canonical, relative POSIX file names contained in the supplied root."""
    relative = PurePosixPath(name)
    require(relative.parts and not relative.is_absolute() and ".." not in relative.parts
            and "\\" not in name and str(relative) == name, f"Invalid relative path: {name!r}")
    path = (root / name).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file(), f"Not a file inside {root}: {name}")
    return path


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def checksums(path):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line.rstrip("\r\n"))
            require(match, f"Invalid SHA-256 entry at {path}:{line_number}")
            checksum, name = match.groups()
            require(name not in result, f"Duplicate checksum entry: {name}")
            result[name] = checksum
    return result


def same_names(actual, expected, what):
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    require(not (missing or extra), f"{what}: missing {missing[:5]}, unexpected {extra[:5]}")


def training_time(path):
    last = None
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                last = line
    if last is None:
        return None
    record = json.loads(last)
    value = record.get("sec", record.get("t"))
    if value is None:
        return None
    seconds = float(value)
    require(math.isfinite(seconds) and seconds >= 0, f"Invalid training time in {path}")
    return seconds


def verify_plan(source, row):
    name, number = row["plan"], row["plan_line"]
    require(name.startswith("plans/runs/") and type(number) is int and number >= 1,
            f"Invalid plan reference for {row['path']}")
    lines = local_file(source, name).read_text(encoding="utf-8").splitlines()
    require(number <= len(lines), f"Missing plan line {name}:{number}")
    line = lines[number - 1]
    run = re.escape(row["run"])
    group = PurePosixPath(row["path"]).parent.name
    require(not line.lstrip().startswith("#")
            and re.search(rf"(?:^|[;\s])R={run}(?=[;\s]|$)", line)
            and re.search(rf"(?:^|[;\s])W=\$D/out/{group}/\$R(?=[;\s]|$)", line),
            f"{name}:{number} does not declare both the run and output directory for {row['path']}")


def verify(root, source):
    release = root / "release"
    pins = checksums(local_file(source, "release/SHA256SUMS"))
    for name in METADATA:
        actual = local_file(root, f"release/{name}")
        reference = local_file(source, f"release/{name}")
        require(digest(actual) == pins[name], f"Release checksum mismatch for {name}")
        if actual != reference:
            require(digest(reference) == pins[name], f"Source checkout checksum mismatch for {name}")

    hashes = checksums(release / "files.sha256")
    observed = {path.relative_to(root).as_posix() for directory in DATA_DIRECTORIES
                for path in (root / directory).rglob("*") if path.is_file() or path.is_symlink()}
    same_names(observed, hashes, "Data files")
    run_files = defaultdict(list)
    total_bytes = 0
    for name, checksum in hashes.items():
        path = local_file(root, name)
        require(digest(path) == checksum, f"SHA-256 mismatch for {name}")
        size = path.stat().st_size
        total_bytes += size
        parts = PurePosixPath(name).parts
        if len(parts) >= 4 and "/".join(parts[:2]) in BENCHMARKS:
            run_files["/".join(parts[:3])].append((path, size))

    with (release / "runs.jsonl").open(encoding="utf-8") as stream:
        rows = {}
        for line in stream:
            row = json.loads(line)
            name = row["path"]
            require(name not in rows, f"Duplicate run {name}")
            rows[name] = row
    completed = {path.parent.relative_to(root).as_posix() for path in (root / "res").rglob("RUN.done")}
    same_names(completed, rows, "Completed runs")
    same_names(run_files, rows, "Indexed run directories with stored files")

    summary = {}
    for group, (benchmark, key, expected_runs, expected_logged, expected_hours, expected_longest) in BENCHMARKS.items():
        names = sorted(name for name in rows if PurePosixPath(name).parent.as_posix() == group)
        on_disk = {path.relative_to(root).as_posix() for path in (root / group).iterdir() if path.is_dir()}
        same_names(on_disk, names, group)
        run_seconds = []
        for name in names:
            row = rows[name]
            require(row["benchmark"] == benchmark and row["run"] == PurePosixPath(name).name
                    and "grpo2full" not in row["run"], f"Incorrect benchmark or run name for {name}")
            verify_plan(source, row)
            members = run_files[name]
            require(row["stored_files"] == len(members) and row["stored_bytes"] == sum(n for _, n in members),
                    f"Stored file count or byte count mismatch for {name}")
            logs = sorted(path for path, _ in members if path.name == "train_log.jsonl")
            times = [value for path in logs if (value := training_time(path)) is not None]
            require(row["training_logs_with_time"] == len(times), f"Timed log count mismatch for {name}")
            seconds = row["training_seconds"]
            if times:
                elapsed = sum(times)
                require(type(seconds) in (int, float) and math.isclose(seconds, elapsed, rel_tol=0, abs_tol=1e-9),
                        f"Recorded seconds {seconds!r} disagree with logs ({elapsed}) for {name}")
                run_seconds.append(elapsed)
            else:
                require(seconds is None, f"Unexpected training time for {name}")
        hours = round(sum(run_seconds) / 3600, 1)
        longest = round(max(run_seconds, default=0) / 3600, 1)
        actual = (len(names), len(run_seconds), hours, longest)
        require(actual == (expected_runs, expected_logged, expected_hours, expected_longest),
                f"Appendix G totals disagree for {benchmark}: {actual}")
        summary[key] = dict(runs=len(names), runs_with_training_log=len(run_seconds),
                            training_hours=hours, longest_run_hours=longest)
    summary["all"] = dict(runs=sum(v["runs"] for v in summary.values()),
                          runs_with_training_log=sum(v["runs_with_training_log"] for v in summary.values()),
                          training_hours=round(sum(v["training_hours"] for v in summary.values()), 1),
                          longest_run_hours=max(v["longest_run_hours"] for v in summary.values()))
    for path in (release / "compute.json", local_file(source, "paper/res/compute.json")):
        require(json.loads(path.read_text(encoding="utf-8")) == summary, f"Compute summary mismatch: {path}")
    print(f"Verified {len(hashes):,} data files ({total_bytes:,} bytes) and {len(rows)} completed runs.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Extracted data root (default: current directory)")
    parser.add_argument("--source-root", type=Path, help="Matching source checkout (default: data root if it contains plans, otherwise this script's checkout)")
    arguments = parser.parse_args()
    root = arguments.root.resolve()
    source = arguments.source_root or (root if (root / "plans/runs").is_dir() else Path(__file__).resolve().parents[1])
    try:
        verify(root, source.resolve())
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Verification failed: {error}\n")
