#!/usr/bin/env python3
"""Model registry for docs/MODELS.md: what each eval_dirs/<name> was trained from, read from the training records.

The training record is models/<name>/history.json (run_identity: init weights, data, lr, epochs, net shape, seed ...).
Models archived to another machine have their small record files copied to work/model_meta/<name>/ (see
models/ARCHIVED_MODELS_1028.txt). Older trainers did not write run_identity; those rows show only what history.json has,
and the parent comes from the hand-written table in docs/MODELS.md.

    python3 scripts/model_registry.py           rewrite the generated section of docs/MODELS.md and check it
    python3 scripts/model_registry.py --check   only check (exit 1 if an eval_dirs name has no row in the name table)
"""

import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_ROOT", Path.home() / "binbo-shogi-data"))
DOC = REPO / "docs/MODELS.md"
BEGIN, END = "<!-- AUTO BEGIN (scripts/model_registry.py) -->", "<!-- AUTO END -->"


def record(name):
    for base in (DATA / "models", DATA / "work/model_meta"):
        h = base / name / "history.json"
        if h.exists():
            cfg = base / name / "model_config.json"
            return (json.loads(h.read_text(encoding="utf-8")),
                    json.loads(cfg.read_text(encoding="utf-8")) if cfg.exists() else {})
    return None, {}


def short_path(p):
    p = Path(str(p))
    return p.name if p.parent.name in ("models", "caches", "") else f"{p.parent.name}/{p.name}"


def psv_summary(spec):
    """'.../suisho5_c000.bin:0:15987500,...' -> '公開 c000〜c015 (16 チャンク)', with ranges counted per chunk."""
    parts = [x for x in str(spec).split(",") if x]
    chunks = sorted({int(re.search(r"_c(\d+)\.bin", x).group(1)) for x in parts})
    ranged = sum(1 for x in parts if ".bin:" in x)
    label = f"c{chunks[0]:03d}" if len(chunks) == 1 else (
        f"c{chunks[0]:03d}〜c{chunks[-1]:03d}" if chunks == list(range(chunks[0], chunks[-1] + 1))
        else ",".join(f"c{c:03d}" for c in chunks))
    whole = ranged == 0 or ranged == 4 * len(chunks)
    return f"公開 {label} ({len(chunks)} チャンク{'' if whole else f', {ranged} 範囲'})"


def row(name):
    h, cfg = record(name)
    if h is None:
        return [name, "", "", "", "", "", "", "記録なし"]
    ri = h.get("run_identity") or {}
    init = ri.get("init_weights")
    parent = Path(init).parent.name if init else ("ゼロから" if ri else "?")
    data = ri.get("manifest") or ri.get("compact_cache") or ri.get("cache_dir") or ""
    data = psv_summary(ri["psv_chunks"]) if ri.get("psv_chunks") else short_path(data) if data else ""
    fd = ri.get("feature_dim", cfg.get("feature_dim"))
    h1 = ri.get("hidden_dim", cfg.get("hidden_dim"))
    h2 = ri.get("hidden_dim2", cfg.get("hidden_dim2")) or h1
    net = f"{fd}x2-{h1}-{h2}" if fd else ""
    sched = ri.get("lr_schedule", "")
    lr = f"{h.get('lr')}" + (f" {sched}" if sched and sched != "none" else "")
    obj = h.get("objective", "")
    lam = ri.get("wdl_lambda", ri.get("cp_result_lambda"))
    if lam not in (None, 1.0):
        obj += f" λ={lam}"
    flags = [f for f, k in (("lazy", "lazy_ft_adam"), ("factorize", "factorize"), ("mirror", "augment_mirror"))
             if ri.get(k)]
    seed = ri.get("seed", "")
    return [name, parent, data, net, lr, f"{h.get('epochs')} / {h.get('batch_size')}", f"{obj} {' '.join(flags)}".strip(),
            f"seed {seed}" if seed != "" else ("run_identity なし" if not ri else "")]


def table(names):
    head = "| 名前 | 親 (初期の重み) | データ | ネット | 学習率 | 周 / バッチ | 目的・その他 | 備考 |\n|---|---|---|---|---|---|---|---|"
    return head + "\n" + "\n".join("| " + " | ".join(str(c) for c in row(n)) + " |" for n in names)


def main():
    names = sorted(p.name for p in (DATA / "eval_dirs").iterdir() if p.is_dir())
    names += sorted(p.name for p in (DATA / "models").iterdir()
                    if p.is_dir() and p.name not in names)   # trained but never exported for games
    text = DOC.read_text(encoding="utf-8")
    if "--check" not in sys.argv:
        s, e = text.index(BEGIN) + len(BEGIN), text.index(END)
        text = text[:s] + "\n" + table(names) + "\n" + text[e:]
        DOC.write_text(text, encoding="utf-8")
    names_section = text[text.index("\n## 3."):text.index("\n## 4.")]
    hand = set(re.findall(r"^\| `([^`]+)` \|", names_section, flags=re.M))
    missing = [n for n in names if n not in hand]
    unknown = sorted(n for n in hand if n not in names)
    for n in missing:
        print(f"no row in the name table: {n}")
    for n in unknown:
        print(f"name table row with no eval_dirs/models entry: {n}")
    print(f"{len(names)} models, {len(hand)} name-table rows, {len(missing)} missing")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
