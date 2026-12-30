#!/usr/bin/env python3
"""reports/trainer_speed_1536.md: the GPU time of one update by kernel, from a torch.profiler chrome trace that
speed1536_probe.py wrote (work/trainer_speed_1536/<name>_trace.json, a window of `steps` updates).

    python3 experiments/alphazero/speed1536_trace.py <trace.json> <steps> [--json out.json]

Prints, per update: each kernel's (and memcpy / memset's) summed GPU time and launch count, the summed kernel time,
the time the GPU had at least one kernel running (union of the intervals), the span from the first to the last GPU
event, and the CUDA runtime launch calls the CPU made."""
from __future__ import annotations

import json
import sys
from collections import defaultdict


def short(name: str) -> str:
    for key in ("adam_fused_m", "table_rows_m", "bag_forward_m", "adam_fused", "table_rows", "bag_forward",
                "prep_keys", "group", "krows", "head_step"):
        if name == key:
            return name
    if "sgemm" in name or "gemm" in name or "gemv" in name:
        return "matmul (cuBLAS / cutlass)"
    if "radix_sort" in name or "DeviceScan" in name or "cub::" in name:
        return "sort / scan (cub)"
    if "reduce_kernel" in name:
        return "reduce (sum / min / mean)"
    if "Memcpy" in name or "Memset" in name:
        return name.split("(")[0].strip()
    if "elementwise" in name or "Functor" in name or "index" in name or "CatArray" in name or "fill" in name.lower():
        return "small elementwise / index ops (PyTorch)"
    return name[:60]


def main() -> int:
    path, steps = sys.argv[1], int(sys.argv[2])
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    tr = json.load(open(path))
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    gpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    launches = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "cuda_runtime"
                and ("Launch" in e.get("name", ""))]
    by = defaultdict(lambda: [0.0, 0])
    by_raw = defaultdict(lambda: [0.0, 0])
    for e in gpu:
        by[short(e["name"])][0] += e["dur"]
        by[short(e["name"])][1] += 1
        by_raw[e["name"][:100]][0] += e["dur"]
        by_raw[e["name"][:100]][1] += 1
    iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in gpu)
    busy, cur_s, cur_e = 0.0, None, None
    for s, t in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, t
        else:
            cur_e = max(cur_e, t)
    if cur_e is not None:
        busy += cur_e - cur_s
    span = iv[-1][1] - iv[0][0] if iv else 0.0
    ksum = sum(v[0] for v in by.values())
    res = {"steps": steps, "kernel_sum_ms": ksum / 1e3 / steps, "gpu_busy_ms": busy / 1e3 / steps,
           "gpu_span_ms": span / 1e3 / steps, "gpu_events_per_update": len(gpu) / steps,
           "launch_calls_per_update": len(launches) / steps,
           "groups": {k: [v[0] / 1e3 / steps, v[1] / steps] for k, v in sorted(by.items(), key=lambda kv: -kv[1][0])},
           "top_raw": [[k, v[0] / 1e3 / steps, v[1] / steps] for k, v in
                       sorted(by_raw.items(), key=lambda kv: -kv[1][0])[:25]]}
    print(f"per update: kernels {res['kernel_sum_ms']:.3f} ms, GPU busy {res['gpu_busy_ms']:.3f} ms, span "
          f"{res['gpu_span_ms']:.3f} ms, GPU events {res['gpu_events_per_update']:.0f}, launch calls "
          f"{res['launch_calls_per_update']:.0f}")
    for k, (ms, n) in res["groups"].items():
        print(f"  {ms:8.3f} ms  {n:6.1f}x  {k}")
    if out_json:
        json.dump(res, open(out_json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
