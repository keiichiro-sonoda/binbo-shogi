#!/usr/bin/env python3
"""Model registry for docs/MODELS.md: what each eval_dirs/<name> was trained from, read from the training records.

The training record is models/<name>/history.json (run_identity: init weights, data, lr, epochs, net shape, seed ...).
Models archived to another machine have their small record files copied to work/model_meta/<name>/ (see
models/ARCHIVED_MODELS_1028.txt). Older trainers did not write run_identity; those rows show only what history.json has,
and the parent comes from the hand-written table in docs/MODELS.md.

    python3 scripts/model_registry.py           rewrite the generated section of docs/MODELS.md and check it
    python3 scripts/model_registry.py selftest  the public / private split of the name table (no data needed)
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
# the non-public appendix (kept only in the maintainer's checkout): rows that are not published yet. Its name-table
# rows count as named, and its models go to its own generated table instead of the public one (2026-12-01)
PRIVATE_DOC = REPO / "private/MODELS_private.md"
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
    found = [re.search(r"_c(\d+)(?:\.partial)?\.bin", x) for x in parts]
    if not all(found):       # not the public chunks (e.g. Task 290's slice files): the file names and the ranges
        files = sorted({Path(x.split(".bin")[0] + ".bin").name for x in parts})
        return f"{', '.join(files)} ({len(parts)} 範囲)"
    chunks = sorted({int(m.group(1)) for m in found})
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


def hand_names(text):
    """The names in the hand-written name table: section 3 up to the next "## " heading (the appendix may keep
    other tables, e.g. the original wording of rewritten public rows, after it), or the whole text without one."""
    if "\n## 3." in text:
        s = text.index("\n## 3.")
        e = text.find("\n## ", s + 1)
        text = text[s:e if e >= 0 else len(text)]
    return set(re.findall(r"^\| `([^`]+)` \|", text, flags=re.M))


def fill(text, names):
    s, e = text.index(BEGIN) + len(BEGIN), text.index(END)
    return text[:s] + "\n" + table(names) + "\n" + text[e:]


def run(data, doc, private_doc, check):
    names = sorted(p.name for p in (data / "eval_dirs").iterdir() if p.is_dir())
    names += sorted(p.name for p in (data / "models").iterdir()
                    if p.is_dir() and p.name not in names)   # trained but never exported for games
    text = doc.read_text(encoding="utf-8")
    ptext = private_doc.read_text(encoding="utf-8") if private_doc.is_file() else ""
    prows = hand_names(ptext) if ptext else set()
    patterns = {n for n in prows if any(c in n for c in "*?[")}   # a name pattern (e.g. task305_*): its models'
    private = prows - patterns                                    # generated rows go to the appendix too
    from fnmatch import fnmatchcase

    def is_private(n):
        return n in private or any(fnmatchcase(n, pat) for pat in patterns)

    public_names = [n for n in names if not is_private(n)]
    if not check:
        text = fill(text, public_names)
        doc.write_text(text, encoding="utf-8")
        if ptext and BEGIN in ptext and END in ptext:
            private_doc.write_text(fill(ptext, [n for n in names if is_private(n)]), encoding="utf-8")
    hand = hand_names(text) | private
    missing = [n for n in names if n not in hand]
    unknown = sorted(n for n in hand if n not in names)
    for n in missing:
        print(f"no row in the name table: {n}")
    for n in unknown:
        print(f"name table row with no eval_dirs/models entry: {n}")
    both = sorted(hand_names(text) & private)
    for n in both:
        print(f"name in both the public and the private table: {n}")
    print(f"{len(names)} models, {len(hand)} name-table rows ({len(private)} private), {len(missing)} missing")
    return 1 if missing or both else 0


def selftest():
    import tempfile
    bad = []
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for n in ("pub_a", "priv_b"):
            (d / "eval_dirs" / n).mkdir(parents=True)
        (d / "models").mkdir()
        doc = d / "MODELS.md"
        sec = "\n## 3. names\n| `pub_a` | x |\n\n## 4. gen\n" + BEGIN + "\nold\n" + END + "\n"
        doc.write_text("# m\n" + sec, encoding="utf-8")
        pdoc = d / "MODELS_private.md"
        pdoc.write_text("# p\n\n## 3. pending\n| `priv_b` | y |\n\n## original wording\n| `pub_a` | old |\n"
                        + BEGIN + "\n" + END + "\n", encoding="utf-8")
        global row
        real_row, row = row, (lambda n: [n] + [""] * 7)
        try:
            rc = run(d, doc, pdoc, check=False)
            if rc != 0:
                bad.append("public + private rows: not 0")
            if "priv_b" in doc.read_text(encoding="utf-8") or "priv_b" not in pdoc.read_text(encoding="utf-8").split(BEGIN)[1]:
                bad.append("a private model's generated row went to the public table")
            (d / "eval_dirs" / "pat_c1").mkdir()
            pdoc.write_text("# p\n| `priv_b` | y |\n| `pat_*` | pattern |\n" + BEGIN + "\n" + END + "\n", encoding="utf-8")
            rc = run(d, doc, pdoc, check=False)
            if "pat_c1" in doc.read_text(encoding="utf-8") or "pat_c1" not in pdoc.read_text(encoding="utf-8"):
                bad.append("a model matching a private name pattern went to the public table")
            if rc != 1:
                bad.append("a model with only a pattern (no row of its own) is not reported missing")
            (d / "eval_dirs" / "pat_c1").rmdir()
            pdoc.unlink()
            if run(d, doc, pdoc, check=True) != 1:
                bad.append("without the private appendix the private model is not reported missing")
            pdoc.write_text("| `priv_b` | y |\n| `pub_a` | z |\n", encoding="utf-8")
            if run(d, doc, pdoc, check=True) != 1:
                bad.append("a name in both tables is not reported")
        finally:
            row = real_row
    print(f"MODEL_REGISTRY_SELFTEST {'FAIL' if bad else 'PASS'}" + "".join(f"\n  NG {b}" for b in bad))
    return 1 if bad else 0


def main():
    if "selftest" in sys.argv[1:]:
        return selftest()
    return run(DATA, DOC, PRIVATE_DOC, "--check" in sys.argv)


if __name__ == "__main__":
    sys.exit(main())
