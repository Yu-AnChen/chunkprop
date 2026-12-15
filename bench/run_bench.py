"""
Time mcquant and chunkprop on the same inputs.

Each run is a subprocess; its whole process tree (chunkprop's workers
included) is polled for peak resident memory and CPU time. Runs alternate
order between repeats (A B / B A ...) so neither tool always gets the warmer
file cache. One JSON line per run is appended to <out>/results.jsonl.

    pixi run -e bench python bench/run_bench.py --name LSP69044 \
        --image IMG --masks M1 M2 --markers CSV --out bench-results/LSP69044 \
        --runs mcquant chunkprop:1 chunkprop:4 --repeats 1
"""

import argparse
import datetime
import json
import pathlib
import platform
import shutil
import subprocess
import time

import psutil

POLL_S = 0.5


def build_cmd(tool, n_jobs, a, out_dir):
    if tool == "mcquant":
        return [shutil.which("mcquant"), "--masks", *a.masks, "--image", a.image,
                "--output", str(out_dir), "--channel_names", a.markers]  # fmt: skip
    return [shutil.which("chunkprop"), "--mask", *a.masks, "--image", a.image,
            "--channel-names", a.markers, "--output", str(out_dir),
            "--n-jobs", str(n_jobs)]  # fmt: skip


def run_monitored(cmd, log_path):
    """Run cmd; return (returncode, wall_s, cpu_s, peak_rss_bytes)."""
    cpu = {}  # (pid, create_time) -> last seen user+system seconds
    peak = 0
    with open(log_path, "w") as log:
        t0 = time.perf_counter()
        proc = psutil.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            rss = 0
            try:
                procs = [proc, *proc.children(recursive=True)]
            except psutil.NoSuchProcess:
                break
            for p in procs:
                try:
                    with p.oneshot():
                        rss += p.memory_info().rss
                        t = p.cpu_times()
                        cpu[(p.pid, p.create_time())] = t.user + t.system
                except psutil.Error:
                    pass
            peak = max(peak, rss)
            time.sleep(POLL_S)
        proc.wait()  # the loop can exit via NoSuchProcess before poll() sees it
        wall = time.perf_counter() - t0
    return proc.returncode, wall, sum(cpu.values()), peak


def tool_versions():
    import chunkprop
    from importlib.metadata import version

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    return {"chunkprop": f"{chunkprop.__version__} ({commit})",
            "mcquant": version("mcquant"), "skimage": version("scikit-image"),
            "numpy": version("numpy"), "tifffile": version("tifffile")}  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--masks", nargs="+", required=True)
    ap.add_argument("--markers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", default=["mcquant", "chunkprop:4"],
                    help="mcquant and/or chunkprop:<n_jobs>")  # fmt: skip
    ap.add_argument("--repeats", type=int, default=1)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {"host": platform.node(), "cpus": psutil.cpu_count(),
           "ram_gb": round(psutil.virtual_memory().total / 2**30), **tool_versions()}  # fmt: skip

    runs = [(r.split(":")[0], int(r.split(":")[1]) if ":" in r else 1) for r in a.runs]
    for rep in range(a.repeats):
        for tool, n_jobs in runs if rep % 2 == 0 else runs[::-1]:
            run_id = f"{tool}-j{n_jobs}-r{rep}"
            run_dir = out / run_id
            if run_dir.exists():
                shutil.rmtree(run_dir)
            run_dir.mkdir()
            cmd = build_cmd(tool, n_jobs, a, run_dir)
            started = datetime.datetime.now().isoformat(timespec="seconds")
            print(f"[{started}] {run_id} ...", flush=True)
            rc, wall, cpu_s, peak = run_monitored(cmd, run_dir / "stdout.log")
            rec = {"name": a.name, "run_id": run_id, "tool": tool, "n_jobs": n_jobs,
                   "rep": rep, "started": started, "returncode": rc,
                   "wall_s": round(wall, 1), "cpu_s": round(cpu_s, 1),
                   "peak_rss_gb": round(peak / 2**30, 2), "cmd": cmd, **env}  # fmt: skip
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"    rc={rc} wall={wall:.0f}s cpu={cpu_s:.0f}s "
                  f"peak={peak / 2**30:.1f} GB", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
