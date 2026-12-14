"""Run prime-rl's grouped-GEMM benchmark over a grid, several times per cell, and keep every raw result.

    python sweep.py --script ../prime-rl/benchmarks/llep/bench_grouped_gemm.py --out results/h200.jsonl

The upstream script is run unmodified, once per repetition, as its own process. Each run appends one
JSON line: the cell, the repetition, the parsed timings, the full stdout, and the machine it ran on.
Nothing is averaged here. Medians, min and max are computed later from this file.
"""

import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import time

# "  torch._grouped_mm (CUTLASS)     12.345 ms     123 TFLOP/s (useful)"
ROW = re.compile(r"^\s{2}(?P<name>.+?)\s+(?P<ms>[\d.]+) ms\s+(?P<tflops>[\d.]+) TFLOP/s")
HEADER = re.compile(r"^routes=(\d+) experts=(\d+) skew=([\d.]+) busiest=(\d+)")


def parse(stdout: str) -> dict:
    """Timings by contender from one run's stdout. The padded-bmm name carries a row count; drop it."""
    out = {"contenders": {}, "busiest": None, "notes": []}
    for line in stdout.splitlines():
        if m := HEADER.match(line):
            out["busiest"] = int(m.group(4))
        elif m := ROW.match(line):
            name = re.sub(r" \(\d+ rows\)$", "", m.group("name"))
            out["contenders"][name] = {"ms": float(m.group("ms")), "tflops": float(m.group("tflops"))}
        elif line.strip():
            out["notes"].append(line.strip())
    return out


def environment(script: str) -> dict:
    """Hardware and software versions, read from the machine, never typed by hand."""
    env = {"python": sys.version.split()[0], "script": os.path.abspath(script)}
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_build"] = torch.version.cuda
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            env["gpu"] = torch.cuda.get_device_name(0)
            env["compute_capability"] = f"{major}.{minor}"
            env["gpu_mem_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except ImportError:
        env["torch"] = None
    try:
        import deep_gemm  # noqa: F401

        env["deep_gemm"] = True
    except Exception:
        env["deep_gemm"] = False

    def sh(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip() or None
        except Exception:
            return None

    env["driver"] = sh("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
    env["upstream_commit"] = sh("git", "-C", os.path.dirname(os.path.abspath(script)), "rev-parse", "--short", "HEAD")
    return env


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--script", required=True, help="path to prime-rl's bench_grouped_gemm.py")
    p.add_argument("--out", required=True, help="JSON lines file to append to")
    p.add_argument("--routes", type=int, nargs="+", default=[8192, 49152, 196608])
    p.add_argument("--experts", type=int, nargs="+", default=[8, 32, 128])
    p.add_argument("--skew", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--timeout", type=int, default=600, help="seconds per run")
    args = p.parse_args()

    env = environment(args.script)
    print(json.dumps(env), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    cells = list(itertools.product(args.routes, args.experts, args.skew))
    for i, (routes, experts, skew) in enumerate(cells, 1):
        for rep in range(args.reps):
            cmd = [sys.executable, args.script, "--routes", str(routes), "--experts", str(experts), "--skew", str(skew)]
            start = time.time()
            try:
                run = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                code, stdout, stderr = run.returncode, run.stdout, run.stderr
            except subprocess.TimeoutExpired as e:
                code, stdout, stderr = "timeout", e.stdout or "", e.stderr or ""
            row = {
                "routes": routes,
                "experts": experts,
                "skew": skew,
                "rep": rep,
                "exit": code,
                "seconds": round(time.time() - start, 1),
                **parse(stdout),
                "stdout": stdout,
                # Upstream prints every row at the end, so a run that crashes part-way has none.
                "stderr_tail": stderr[-800:] if code != 0 else "",
                "env": env,
                "time": time.time(),
            }
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            got = ", ".join(f"{k.split(' ')[0]} {v['ms']:.2f}ms" for k, v in row["contenders"].items()) or "no rows"
            print(f"[{i}/{len(cells)}] routes={routes} experts={experts} skew={skew} rep={rep} exit={code}: {got}", flush=True)


if __name__ == "__main__":
    main()
