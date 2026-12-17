"""
Time mcquant and chunkprop on the same inputs.

Each run is a subprocess; its whole process tree (chunkprop's workers
included) is polled for peak resident memory and CPU time. Runs alternate
order between repeats (A B / B A ...) so neither tool always gets the warmer
file cache. Network bytes received are recorded too, to show whether the
image really came over the share or from the OS cache. One JSON line per run
is appended to <out>/results.jsonl; a per-poll timeline goes to
<run_dir>/timeline.csv.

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
    props = a.intensity_props or []
    if tool == "mcquant":
        return [shutil.which("mcquant"), "--masks", *a.masks, "--image", a.image,
                "--output", str(out_dir), "--channel_names", a.markers,
                *(["--intensity_props", *props] if props else [])]  # fmt: skip
    return [shutil.which("chunkprop"), "--mask", *a.masks, "--image", a.image,
            "--channel-names", a.markers, "--output", str(out_dir),
            "--n-jobs", str(n_jobs),
            *(["--intensity-props", *props] if props else [])]  # fmt: skip


def run_monitored(cmd, run_dir):
    """
    Run cmd; return (returncode, wall_s, cpu_s, peak_rss_bytes, read_bytes,
    net_recv_bytes, disk_read_bytes). Also writes run_dir/timeline.csv, one
    row per poll.

    read_bytes is what the process tree asked the OS to read (cache hits
    included); net_recv_bytes is what the machine received over the network
    and disk_read_bytes what it read from its physical disks (both
    machine-wide, so other activity adds a little). net_recv / read (share)
    or disk_read / read (local disk) shows how much was really fetched vs
    served from the file system cache.
    """
    cpu = {}  # (pid, create_time) -> last seen user+system seconds
    reads = {}  # (pid, create_time) -> last seen read_bytes
    peak = 0
    net0 = psutil.net_io_counters().bytes_recv
    disk0 = _disk_read_bytes()
    with (
        open(run_dir / "stdout.log", "w") as log,
        open(run_dir / "timeline.csv", "w") as tl,
    ):
        tl.write("time,elapsed_s,rss_gb,cpu_s,read_gb,net_recv_gb,disk_read_gb\n")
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
                        key = (p.pid, p.create_time())
                        rss += p.memory_info().rss
                        t = p.cpu_times()
                        cpu[key] = t.user + t.system
                        reads[key] = p.io_counters().read_bytes
                except psutil.Error:
                    pass
            peak = max(peak, rss)
            net = psutil.net_io_counters().bytes_recv - net0
            disk = _disk_read_bytes() - disk0
            tl.write(f"{datetime.datetime.now():%H:%M:%S.%f},{time.perf_counter() - t0:.1f},"
                     f"{rss / 2**30:.3f},{sum(cpu.values()):.1f},"
                     f"{sum(reads.values()) / 2**30:.3f},{net / 2**30:.3f},{disk / 2**30:.3f}\n")  # fmt: skip
            time.sleep(POLL_S)
        proc.wait()  # the loop can exit via NoSuchProcess before poll() sees it
        wall = time.perf_counter() - t0
    net = psutil.net_io_counters().bytes_recv - net0
    disk = _disk_read_bytes() - disk0
    return (proc.returncode, wall, sum(cpu.values()), peak, sum(reads.values()),
            net, disk)  # fmt: skip


def _disk_read_bytes():
    return sum(d.read_bytes for d in psutil.disk_io_counters(perdisk=True).values())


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
    ap.add_argument("--intensity-props", nargs="+",
                    help="extra intensity props, passed to both tools")  # fmt: skip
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
            rc, wall, cpu_s, peak, read_b, net_b, disk_b = run_monitored(cmd, run_dir)
            rec = {"name": a.name, "run_id": run_id, "tool": tool, "n_jobs": n_jobs,
                   "rep": rep, "started": started, "returncode": rc,
                   "wall_s": round(wall, 1), "cpu_s": round(cpu_s, 1),
                   "peak_rss_gb": round(peak / 2**30, 2),
                   "read_gb": round(read_b / 2**30, 2),
                   "net_recv_gb": round(net_b / 2**30, 2),
                   "disk_read_gb": round(disk_b / 2**30, 2), "cmd": cmd, **env}  # fmt: skip
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"    rc={rc} wall={wall:.0f}s cpu={cpu_s:.0f}s "
                  f"peak={peak / 2**30:.1f} GB read={read_b / 2**30:.1f} GB "
                  f"net={net_b / 2**30:.1f} GB disk={disk_b / 2**30:.1f} GB", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
