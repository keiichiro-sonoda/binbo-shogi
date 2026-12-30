"""Big-net speed (reports/npu_bignet.md): is the whole 8-bit packed net on the NPU? ASCII only.
Two checks, both printed on one PLACE line:
 1. the compiled cache's context.json: the subgraphs (metaDef) VitisAI made, their device, and their inputs / outputs.
    "One piece" = exactly one metaDef, on the DPU, from the input to both outputs (policy and value).
 2. the ops "partitioned to CPU" in the verbose ORT log (the same check as an earlier operator test: the subgraph
    count alone misses ops left on the CPU). The session is made in a child process whose stdout / stderr go to a file
    at the OS level, so the native log is caught (a redirect inside Python does not reach onnxruntime's own C runtime).
usage: python place_check.py <xint8.onnx> <cache_dir> <key>     (the key's cache folder is removed first)
"""
import collections
import json
import os
import re
import shutil
import subprocess
import sys

INSTALL = os.environ.get("RYZEN_AI_INSTALLATION_PATH", r"C:\Program Files\RyzenAI\1.7.0")
XCLBIN = os.path.join(INSTALL, "voe-4.0-win_amd64", "xclbins", "phoenix", "4x4.xclbin")

if sys.argv[1] == "--child":
    import onnxruntime as ort
    q, cache, key = sys.argv[2:5]
    so = ort.SessionOptions()
    so.log_severity_level = 0
    s = ort.InferenceSession(q, sess_options=so, providers=["VitisAIExecutionProvider"], provider_options=[{
        "target": "X1", "xlnx_enable_py3_round": 0, "xclbin": XCLBIN,
        "cache_dir": cache, "cache_key": key, "enable_cache_file_io_in_mem": 0}])
    print("SESSION_OK", s.get_providers(), flush=True)
    sys.exit(0)

q, cache, key = sys.argv[1:4]
shutil.rmtree(os.path.join(cache, key), ignore_errors=True)
os.makedirs(cache, exist_ok=True)
logf = os.path.join(cache, f"{key}_verbose.txt")
with open(logf, "wb") as f:
    rc = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--child", q, cache, key], stdout=f, stderr=subprocess.STDOUT).returncode
text = open(logf, encoding="utf-8", errors="replace").read()
flat = text.replace("\r", "").replace("\n", "")
kinds = collections.Counter(re.findall(r"type = ([a-z0-9_-]+)\} is partitioned to CPU", flat))
ctxp = os.path.join(cache, key, "context.json")
try:
    md = json.load(open(ctxp, encoding="utf-8", errors="replace")).get("metaDef", [])
except Exception as e:  # noqa: BLE001
    md, err = None, str(e)
if md is None:
    pieces = f"context_error={err!r}"
else:
    desc = [dict(device=m.get("device"), n_nodes=len(m.get("nodes", [])), inputs=m.get("inputs"), outputs=m.get("outputs")) for m in md]
    one = len(md) == 1 and md[0].get("device") == "DPU" and md[0].get("inputs") == ["input_QuantizeLinear_Output"] and \
        sorted(md[0].get("outputs", [])) == ["policy_QuantizeLinear_Output", "value_QuantizeLinear_Output"]
    pieces = f"pieces={len(md)} one_piece_input_to_both_outputs={one} detail={desc}"
print(f"PLACE {key} child_rc={rc} session_ok={'SESSION_OK' in text} cpu_ops={sum(kinds.values())} kinds={dict(kinds)} "
      f"log_lines={text.count(chr(10))} {pieces}", flush=True)
