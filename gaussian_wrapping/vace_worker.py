"""VACE worker for VSE S3 (slurm/vse_s3_seq.sh): load Wan2.1-VACE ONCE, then run every per-pixel request put in a
queue directory while the GW steps run in between (qwenedit env, same GPU: ~15-26 GB next to the GW fit's ~5 GB).

    python gaussian_wrapping/vace_worker.py --queue <run>/vace_queue --model <VACE dir> --prompt "..." \\
        [--hole depth] [--parent_pid <job script pid>] [vace_edit.py pixels flags: --steps --cfg --seed ...]

Queue protocol: <queue>/<name>.json = {"request": <vace_request.json>, "out": optional out dir}, written as a dot-file
and renamed (atomic; dot-files and READY.json are not entries). Entries run in name order: moved to running/, run with
vace_edit.run_pixels (the same outputs as `vace_edit.py pixels`, stats.json last = the step's done-file), then moved
to done/ (failed/ + <queue>/<name>.err with the traceback on an error; the loop goes on). <queue>/READY.json (pid,
load seconds) is written once the pipe is loaded. The worker exits on <queue>/STOP, when --parent_pid is gone, or
after --idle_s seconds without an entry.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def queue_items(queue):
    """Pending entries: <queue>/*.json except READY.json (glob skips the dot-files a writer renames from)."""
    return [p for p in sorted(glob.glob(os.path.join(queue, "*.json"))) if os.path.basename(p) != "READY.json"]


def serve_loop(a, process, poll_s=None, now=time.time, sleep=time.sleep, empty_cache=None):
    """The worker loop (module docstring); process(request, out) runs one window. Returns [(name, done | failed)]."""
    q = a.queue
    for sub in ("running", "done", "failed"):
        os.makedirs(os.path.join(q, sub), exist_ok=True)
    poll_s = a.poll_s if poll_s is None else poll_s
    log, last = [], now()
    while True:
        if os.path.exists(os.path.join(q, "STOP")):
            print("[vace_worker] STOP file: exit", flush=True)
            break
        if a.parent_pid and not _pid_alive(a.parent_pid):
            print(f"[vace_worker] parent {a.parent_pid} gone: exit", flush=True)
            break
        items = queue_items(q)
        if not items:
            if a.idle_s > 0 and now() - last > a.idle_s:
                print(f"[vace_worker] idle for {a.idle_s:.0f} s: exit", flush=True)
                break
            sleep(poll_s)
            continue
        p = items[0]
        name = os.path.splitext(os.path.basename(p))[0]
        run_p = os.path.join(q, "running", os.path.basename(p))
        shutil.move(p, run_p)
        try:
            job = json.load(open(run_p))
            print(f"[vace_worker] {name}: {job['request']}", flush=True)
            process(job["request"], job.get("out") or None)
            shutil.move(run_p, os.path.join(q, "done", os.path.basename(p)))
            log.append((name, "done"))
        except Exception:
            with open(os.path.join(q, f"{name}.err"), "w") as f:
                f.write(traceback.format_exc())
            shutil.move(run_p, os.path.join(q, "failed", os.path.basename(p)))
            print(f"[vace_worker] {name} FAILED:\n{traceback.format_exc()}", flush=True)
            log.append((name, "failed"))
        if empty_cache is not None:
            empty_cache()
        last = now()
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--model", required=True, help="Wan2.1-VACE diffusers dir")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--hole", choices=["grey", "depth"], default=None, help="hole content (default: the request's)")
    ap.add_argument("--no_reference", action="store_true")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--cond_scale", type=float, default=1.0)
    ap.add_argument("--flow_shift", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--poll_s", type=float, default=2.0)
    ap.add_argument("--idle_s", type=float, default=1800.0, help="exit after this long without an entry (0: never)")
    ap.add_argument("--parent_pid", type=int, default=0, help="exit when this process is gone (the job script)")
    a = ap.parse_args()
    import torch
    import vace_edit
    os.makedirs(a.queue, exist_ok=True)
    t0 = time.time()
    pipe = vace_edit.load_pipe(a)
    load_s = time.time() - t0
    json.dump({"pid": os.getpid(), "load_seconds": load_s}, open(os.path.join(a.queue, "READY.json"), "w"))
    print(f"[vace_worker] VACE loaded in {load_s:.0f} s, polling {a.queue}", flush=True)
    first = [True]

    def process(request, out):
        st = vace_edit.run_pixels(pipe, a, request, out, load_s=load_s if first[0] else 0.0)
        first[0] = False
        p = os.path.join(out or json.load(open(request))["out_dir"], "stats.json")
        st["worker"] = True                          # rewrite the done-file with the worker flag (same content else)
        json.dump(st, open(p + ".tmp", "w"), indent=1)
        os.replace(p + ".tmp", p)
    serve_loop(a, process, empty_cache=torch.cuda.empty_cache if torch.cuda.is_available() else None)


if __name__ == "__main__":
    main()
