#!/usr/bin/env python3
"""公開の道具 (段 5): 非公開版の HEAD から, 一覧で public のパスを公開版のクローンの作業用のブランチに写し,
公開版の門番を流して止まる。**push も PR もしない** (公開は取り消せない。作者の指示があってから人がする)。

    python3 tools/publish/sync.py --target <公開版のクローン> [--base origin/main] [--branch <名前>] [--rev HEAD]
                                  [--denylist <非公開の語の一覧>] [--unpublished-list]
    python3 tools/publish/sync.py selftest      一時の git リポジトリ 2 つでの自己テスト (数秒)

すること:
  1. 写す側 (このリポジトリ) の --rev (既定 HEAD) の一覧 tools/publish/manifest.txt で public に当たるパスを決める。
     決められないパス (どれにも当たらない・食い違う) が 1 つでもあれば, 何も書かずに止まる。
     public のファイルに public でないパスを指す参照が残っていても止まる。--unpublished-list を付けると, 文書
     (DOC_SUFFIXES) から pending のパスを指す参照だけは止めずに, 自動で作る「未公開の一覧」docs/UNPUBLISHED_REFS.md に
     載せて受ける側に書く (作者の決定 2026-12-28)。コードの中の参照, private のパスを指す参照, 数が上限
     (tools/publish/unpublished_refs_max.txt) を超えたときは, 付けても止まる。名前が公開版の門番に当たるパスは数だけ書く。
     一覧はこの道具だけが作るので, 写す側には同じ名前のファイルを置かない (あれば止まる)。
  2. 受ける側 (--target) が git のリポジトリで, 変更のない作業ツリーで, push 先が無効
     (`git remote get-url --push origin` が DISABLED で始まる) ことを確かめる。違えば止まる (push の事故を防ぐ)。
  3. 受ける側で --base (既定 origin/main) から作業用のブランチ (既定 publish-sync-<日時>) を作り, public の全パスを
     写す側の中身 (ファイルの型も) にそろえ, public でない (写す側の一覧に無い) パスは消す。差があれば 1 コミット。
  4. 受ける側で次を流して結果を出す: 公開版の門番 `tools/publish_lint.py --base <base> --private-repo <写す側>`,
     `scripts/check_project_map.py`, 門番自身の試験 (pytest があれば)。門番は終了コード 2 (検査できない) もそのまま出す。
  5. 写す側との差を数える: 受ける側の --base と比べて, 足した・変えた・消したパスの数。
最後の行は `PUBLISH_SYNC <PASS|FAIL|BLOCKED> ...`。受ける側のブランチはそのまま残す (見てから人が決める)。
受ける側の中身は信頼しないデータとして扱う: Python は -I で, 作業の場所を受ける側にして流す。
"""
import argparse
import contextlib
import datetime
import io
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, namedtuple
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import manifest  # noqa: E402
import scope_check  # noqa: E402  (tools/ も sys.path に足す)
import publish_lint  # noqa: E402

LIST_PATH = "docs/UNPUBLISHED_REFS.md"
MAX_PATH = "tools/publish/unpublished_refs_max.txt"
# a reference from one of these may go to the list; every other file (code, configuration, no suffix) still stops
DOC_SUFFIXES = (".md", ".tsv", ".txt", ".json", ".jsonl", ".csv")
CODE_NAMES = ("CMakeLists.txt",)
LIST_HEAD = """# 未公開の一覧

この公開版の文書が名前で指しているが, 公開版にはまだ含まれていないファイルの一覧です。リンク切れの誤りではありません。
公開の道具 `tools/publish/sync.py` が自動で作るので, 手で直さないでください。
"""

# path:line -> target (as written, a trailing / or . dropped; a directory ends in /), cls: pending / private
Ref = namedtuple("Ref", "path line target cls")


def git(repo, *args, binary=False, check=True, env=None):
    r = subprocess.run(["git", "--literal-pathspecs", "-C", str(repo), "-c", "core.quotePath=false", *args],
                       capture_output=True, check=check, env=env)
    return r if not check else (r.stdout if binary else r.stdout.decode("utf-8", "surrogateescape"))


def tree(repo, rev):
    """{path: (mode, blob)} at rev."""
    out = git(repo, "ls-tree", "-r", "-z", rev, binary=True).decode("utf-8", "surrogateescape")
    res = {}
    for rec in out.split("\0"):
        if not rec:
            continue
        meta, path = rec.split("\t", 1)
        mode, typ, blob = meta.split()
        res[path] = (mode, typ, blob)
    return res


TS4 = __import__("re").compile(r"100\.(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+")


def mask(line):
    """The gate's P2 line names what it found (a path, an address): keep the rule and the place, drop the value."""
    if " P2 " in line or line.lstrip().startswith("P2 "):
        line = line.split(" (", 1)[0] + " (値は表示しない)"
    return TS4.sub("<TS>", line)


def say(text):
    print(text, flush=True)


class RefCtx(scope_check.Ctx):
    """scope_check's context that also remembers each non-public target it was asked about: line_checks gives only
    a sentence with the name masked, and the list needs the path itself and its class."""

    def __init__(self, root, rev):
        super().__init__(root, rev)
        self.ref_allow = self.ref_allow_keep      # here only "#@keep" lets a non-public target through
        self.seen = []

    def target_class(self, ref):
        c = super().target_class(ref)
        if c == "nonpublic":
            self.seen.append(ref)
        return c

    def ref(self, path, line, raw):
        t = raw.rstrip("/.")
        inside = [t] if t in self.paths else self.dirs[t]
        # a directory is pending only if everything in it is: one private file makes the whole reference stop
        cls = "pending" if all(self.cls(p) == "pending" for p in inside) else "private"
        return Ref(path, line, t if t in self.paths else t + "/", cls)


def collect_refs(root, rev, pub):
    """Every reference from a public file to a path that is not public, in a fixed order."""
    ctx, refs = RefCtx(root, rev), []
    for p in sorted(pub):
        data = git(root, "cat-file", "blob", pub[p][2], binary=True)
        if b"\0" in data:
            continue
        for n, line in enumerate(data.decode("utf-8", "surrogateescape").splitlines(), 1):
            ctx.seen, out = [], []
            scope_check.line_checks(ctx, p, n, line, [], out)
            raws = [r for r in ctx.seen if not ctx.ref_allowed(r)]
            if len(raws) != sum(k == "ref" for k, _, _ in out):
                raise RuntimeError("scope_check.line_checks と参照の数が合わない")
            refs += [ctx.ref(p, n, r) for r in raws]
    return refs


def is_doc(path):
    return path.endswith(DOC_SUFFIXES) and path.rsplit("/", 1)[-1] not in CODE_NAMES


def shown(path, words):
    """The path as it may stand in the public list, or None if the public gate would object to the name."""
    if scope_check.safe(path, words) != path or any(publish_lint.line_findings(LIST_PATH, "", path, words, False)) \
            or any(publish_lint.path_findings(f"A\t{path}", "")):
        return None
    return "`" + path.replace("|", "\\|") + "`"


def render_list(refs, words):
    """(the text of LIST_PATH, targets listed, targets whose name is withheld). No date, no commit: the same
    references always give the same text."""
    by = {}
    for r in refs:
        by.setdefault(r.target, set()).add((r.path, r.line))
    rows, hidden = [], 0
    for target in sorted(by):
        name = shown(target, words)
        if name is None:
            hidden += 1
            continue
        lines = Counter(p for p, _ in by[target])
        # a referring file is itself in the public repository: withheld only if the gate stops on the line
        src = [(f"`{p}`" if not any(publish_lint.line_findings(LIST_PATH, "", p, words, False)) else "(名前を伏せた文書)")
               + f" ({n} 行)" for p, n in sorted(lines.items())]
        rows.append(f"| {name} | {', '.join(src)} |")
    text = LIST_HEAD
    if rows:
        text += "\n| 未公開のパス | 指している公開のファイル (行の数) |\n|---|---|\n" + "\n".join(rows) + "\n"
    if hidden:
        text += f"\nこのほかに, 名前を伏せた {hidden} 個があります。\n"
    return text, len(rows), hidden


def read_max(root, rev):
    """The limit at rev: the first line that is not a comment, a whole number. None if missing or malformed."""
    lines = [l.split("#", 1)[0].strip() for l in (scope_check.load_at(root, rev, MAX_PATH) or "").splitlines()]
    lines = [l for l in lines if l]
    return int(lines[0]) if len(lines) == 1 and lines[0].isascii() and lines[0].isdigit() else None


def unpublished_list(rev, src, refs, tgt, denylist, allow):
    """The bytes of the list (None: nothing to list), or a string: why to stop."""
    if LIST_PATH in src:
        return f"写す側に {LIST_PATH} がある (この道具が作るファイルなので, 写す側には置かない)"
    try:
        words = publish_lint.load_denylist(tgt, denylist and denylist.resolve())
    except (publish_lint.SetupError, publish_lint.GitError):
        return "非公開の語の一覧が無いので, 未公開の一覧に書く名前を検査できない (--denylist で渡す)"
    words = words + scope_check.denylist(ROOT)[0]
    listed = [r for r in refs if is_doc(r.path) and r.cls == "pending"]
    stops = [r for r in refs if r not in set(listed)]
    code = sum(not is_doc(r.path) for r in stops)
    say(f"PUBLISH_SYNC refs: public でないパスを指す参照 {len(refs)} か所 (一覧に載せる文書の参照 {len(listed)}, "
        f"コードの参照 {code}, private を指す文書の参照 {len(stops) - code})")
    for r in stops[:40]:
        say(f"    {'文書' if is_doc(r.path) else 'コード'} -> {r.cls}  {scope_check.safe(r.path, words)}:{r.line} -> "
            f"{scope_check.safe(r.target, words)}")
    if len(stops) > 40:
        say(f"    ... ほか {len(stops) - 40} か所")
    if stops and not allow:
        return f"一覧に載せられない参照が {len(stops)} か所 (コードの参照と private を指す参照は直してから流す)"
    top = read_max(ROOT, rev)
    if top is None:
        return f"{MAX_PATH} から上限の数を読めない"
    if len(listed) > top:
        return f"一覧に載せる参照が {len(listed)} か所で, 上限 {top} ({MAX_PATH}) を超えた"
    if len(listed) < top:
        say(f"PUBLISH_SYNC refs: 一覧に載せる参照が上限より少ない: {MAX_PATH} の数を {top} から {len(listed)} に下げる")
    if not listed:
        return None
    text, rows, hidden = render_list(listed, words)
    say(f"PUBLISH_SYNC refs: {LIST_PATH} に載せるパス {rows} 個, 名前を伏せたパス {hidden} 個")
    return text.encode("utf-8")


def main(argv):
    if argv[:1] in (["selftest"], ["--selftest"]):
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", required=True, type=Path)
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--branch")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--allow-unpublished-refs", action="store_true",
                    help="public でないパスを指す参照が残っていても止まらずに進む (試しのときだけ)")
    ap.add_argument("--unpublished-list", action="store_true",
                    help=f"文書から pending のパスを指す参照を, 止めずに {LIST_PATH} に載せて書く")
    ap.add_argument("--denylist", type=Path, help="公開版の門番の非公開の語の一覧 (既定: 受ける側の .git/info/publish-denylist)")
    a = ap.parse_args(argv)
    tgt = a.target.resolve()
    rev = git(ROOT, "rev-parse", "--verify", f"{a.rev}^{{commit}}").strip()

    # 1. the public set at rev
    text = git(ROOT, "show", f"{rev}:tools/publish/manifest.txt")
    rules = manifest.parse(text, "manifest.txt")
    src = tree(ROOT, rev)
    pub, undecided = {}, []
    for p, meta in src.items():
        c, _ = manifest.classify(rules, p)
        if c in (None, "ambiguous"):
            undecided.append(p)
        elif c == "public":
            if meta[1] != "blob" or meta[0] not in ("100644", "100755", "120000"):
                say(f"PUBLISH_SYNC BLOCKED public のパスがファイルでない: {p} ({meta[0]} {meta[1]})")
                return 2
            pub[p] = meta
    if undecided:
        say(f"PUBLISH_SYNC BLOCKED 一覧で決まらないパスが {len(undecided)} 本 (manifest.py check で見る)")
        return 2

    # 1b. a reference from a public file to a path that is not public yet (even one the push check lets through by
    # tools/publish/ref_allow.txt under #@later, e.g. a runner to be published after its judgment): stop and list them, so the
    # person decides to publish the target too or to hold the referring file
    refs = collect_refs(ROOT, rev, pub)
    made = {}                                       # path -> bytes this tool writes itself (not in the source)
    if a.unpublished_list:
        got = unpublished_list(rev, src, refs, tgt, a.denylist, a.allow_unpublished_refs)
        if isinstance(got, str):
            say(f"PUBLISH_SYNC BLOCKED {got}")
            return 2
        if got is not None:
            made[LIST_PATH] = got
            oid = subprocess.run(["git", "-C", str(ROOT), "hash-object", "--stdin"], input=got,
                                 capture_output=True, check=True).stdout.decode().strip()
            pub[LIST_PATH] = ("100644", "blob", oid)
    dangling = [] if a.unpublished_list else [(r.path, r.line, scope_check.safe(r.target, [])) for r in refs]
    if dangling:
        say(f"PUBLISH_SYNC refs: public でないパスを指す参照 {len(dangling)} か所 "
            f"({len({d[2] for d in dangling})} 種類の指す先)")
        for p, n, t in dangling[:40]:
            say(f"    {p}:{n} -> {t}")
        if len(dangling) > 40:
            say(f"    ... ほか {len(dangling) - 40} か所")
        if not a.allow_unpublished_refs:
            say("PUBLISH_SYNC BLOCKED 指す先も一緒に public にするか, 指している報告を待たせるかを決めてから流す "
                "(試しなら --allow-unpublished-refs)")
            return 2

    # 2. the target: a git repo, clean, push disabled
    if git(tgt, "rev-parse", "--git-dir", check=False).returncode != 0:
        say("PUBLISH_SYNC BLOCKED --target が git のリポジトリでない")
        return 2
    if git(tgt, "status", "--porcelain", "--untracked-files=all").strip():
        say("PUBLISH_SYNC BLOCKED 受ける側の作業ツリーに変更がある")
        return 2
    for remote in git(tgt, "remote").split():
        url = git(tgt, "remote", "get-url", "--push", remote, check=False).stdout.decode().strip()
        if not url.startswith("DISABLED"):
            say(f"PUBLISH_SYNC BLOCKED 受ける側のリモート {remote} の push 先が無効になっていない "
                "(git remote set-url --push <remote> DISABLED_no_push で無効にしてから流す)")
            return 2
    base = git(tgt, "rev-parse", "--verify", f"{a.base}^{{commit}}").strip()
    branch = a.branch or "publish-sync-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    git(tgt, "checkout", "-q", "-B", branch, base)

    # 3. make the target's tree equal to the public set
    dst = tree(tgt, "HEAD")
    removed = [p for p in dst if p not in pub]
    for p in removed:
        git(tgt, "rm", "-q", "--", p)
    added = changed = 0
    for p, (mode, _, blob) in sorted(pub.items()):
        old = dst.get(p)
        if old and old[0] == mode and old[2] == blob:
            continue
        added += old is None
        changed += old is not None
        data = made[p] if p in made else git(ROOT, "cat-file", "blob", blob, binary=True)
        f = tgt / p
        if f.is_symlink() or f.exists():
            f.unlink() if not f.is_dir() or f.is_symlink() else shutil.rmtree(f)
        f.parent.mkdir(parents=True, exist_ok=True)
        if mode == "120000":
            os.symlink(data.decode("utf-8", "surrogateescape"), f)
        else:
            f.write_bytes(data)
            os.chmod(f, 0o755 if mode == "100755" else 0o644)
        git(tgt, "add", "--", p)
    say(f"PUBLISH_SYNC copy: 足した {added}, 変えた {changed}, 消した {len(removed)} (public {len(pub)} 本, "
        f"写す側 {rev[:12]}, 受ける側の base {base[:12]}, ブランチ {branch})")
    if git(tgt, "diff", "--cached", "--quiet", check=False).returncode != 0:
        env = dict(os.environ, GIT_AUTHOR_NAME=git(ROOT, "config", "user.name").strip(),
                   GIT_AUTHOR_EMAIL=git(ROOT, "config", "user.email").strip())
        env.update(GIT_COMMITTER_NAME=env["GIT_AUTHOR_NAME"], GIT_COMMITTER_EMAIL=env["GIT_AUTHOR_EMAIL"])
        git(tgt, "commit", "-q", "-m", "非公開版の公開する範囲を写す (tools/publish/sync.py)", env=env)
    else:
        say("PUBLISH_SYNC copy: 差なし (コミットしない)")

    # 4. the public repo's own gate, the ledger check, the gate's tests
    results = []

    def run(label, cmd, ok_codes=(0,)):
        r = subprocess.run(cmd, cwd=tgt, capture_output=True, text=True, errors="replace")
        tail = (r.stdout + r.stderr).strip().splitlines()
        say(f"PUBLISH_SYNC {label}: rc={r.returncode}")
        for line in tail[-15:]:
            say(f"    {mask(line)[:300]}")
        results.append((label, r.returncode in ok_codes, r.returncode))

    py = sys.executable
    deny = ["--denylist", str(a.denylist.resolve())] if a.denylist else []
    run("publish_lint", [py, "-I", "tools/publish_lint.py", "--base", base, "--private-repo", str(ROOT), *deny])
    if (tgt / "scripts/check_project_map.py").is_file():
        run("check_project_map", [py, "-I", "scripts/check_project_map.py"])
    if subprocess.run([py, "-I", "-c", "import pytest"], capture_output=True).returncode == 0:
        run("test_publish_lint", [py, "-I", "-m", "pytest", "-q", "tests/test_publish_lint.py"])
    else:
        say("PUBLISH_SYNC test_publish_lint: pytest が無いので流していない")
        results.append(("test_publish_lint", False, None))
    ok = all(r[1] for r in results)
    say(f"PUBLISH_SYNC {'PASS' if ok else 'FAIL'} " + " ".join(f"{l}={rc}" for l, _, rc in results)
        + " (push と PR はしていない)")
    return 0 if ok else 1


def selftest():
    """Two throwaway repositories (source, target): what must pass, what must stop, what must be withheld."""
    global ROOT
    bad, keep_root, keep_env = [], ROOT, dict(os.environ)
    word = "zq" + "xprivword"                       # a private word (only the temporary list holds it as a line)
    for k in [k for k in os.environ if k.startswith("GIT_")]:
        del os.environ[k]                           # run from a hook, GIT_DIR would point at the real repository
    os.environ.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
    try:
        with tempfile.TemporaryDirectory() as d:
            ROOT, tgt = Path(d) / "src", Path(d) / "dst"
            rules = ("public tools/**\nprivate tools/publish/manifest.txt\npublic docs/**\npublic tests/**\n"
                     "pending docs/later*\npending docs/later_dir/**\npending docs/mixed/*\nprivate docs/mixed/p.md\nprivate docs/priv.md\n")

            def commit(repo, files, drop=()):
                for rel, text in files.items():
                    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
                    (repo / rel).write_text(text, encoding="utf-8")
                for rel in drop:
                    (repo / rel).unlink()
                git(repo, "add", "-A")
                git(repo, "commit", "-q", "-m", "x")

            def run(name, *extra, base="main"):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = main(["--target", str(tgt), "--base", base, "--branch", name, *extra])
                return rc, buf.getvalue()

            def expect(label, got, *needles, blocked):
                rc, text = got
                if ("PUBLISH_SYNC BLOCKED" in text) != blocked or (rc == 2) != blocked:
                    bad.append(f"{label}: rc={rc}, 止まる={blocked} のはず")
                bad.extend(f"{label}: 出力に無い: {n}" for n in needles if n not in text)
                if blocked and "PUBLISH_SYNC copy" in text:
                    bad.append(f"{label}: 止まったのに書いた")
                if not blocked and "PUBLISH_SYNC publish_lint: rc=0" not in text:
                    bad.append(f"{label}: 公開版の門番が通らない: {text[-600:]}")

            for r in (ROOT, tgt):
                git(Path(d), "init", "-q", "-b", "main", str(r))
                git(r, "config", "user.name", "t")
                git(r, "config", "user.email", "t" + "@" + "example.com")
                (r / ".git/info").mkdir(exist_ok=True)
                (r / ".git/info/publish-denylist").write_text(word + "\n", encoding="utf-8")
            hid = f"docs/later_{word}.md"
            # docs/a.md is in the target already: the gate reads only new lines, so the word in it is the list's to hide
            a_md = f"docs/later.md と docs/later.md\n[表](later.md)\n{hid}\ndocs/later_1234567.md\n"
            commit(tgt, {"docs/old.md": "x\n", "docs/a.md": a_md})
            commit(ROOT, {"tools/publish/manifest.txt": rules, MAX_PATH: "# 上限\n6\n",
                          "tools/publish_lint.py": Path(publish_lint.__file__).read_text(encoding="utf-8"),
                          "tests/test_publish_lint.py": "def test_x():\n    pass\n",
                          "docs/later.md": "x\n", "docs/later_dir/a.md": "x\n", hid: "x\n", "docs/priv.md": "x\n",
                          "docs/mixed/p.md": "x\n", "docs/mixed/q.md": "x\n",
                          "docs/a.md": a_md, "docs/later_1234567.md": "x\n",
                          "docs/b.tsv": "x\tdocs/later_dir/\n"})
            # 1. without the option: stops as before
            expect("引数なし", run("t1"), "参照 6 か所 (4 種類の指す先)", "--allow-unpublished-refs", blocked=True)
            # 2. passes; the list is as expected; the hidden name is nowhere
            got = run("t2", "--unpublished-list")
            expect("通る例", got, "載せるパス 2 個, 名前を伏せたパス 2 個", "消した 1", blocked=False)
            text = git(tgt, "show", f"t2:{LIST_PATH}")
            want = LIST_HEAD + ("\n| 未公開のパス | 指している公開のファイル (行の数) |\n|---|---|\n"
                                "| `docs/later.md` | `docs/a.md` (2 行) |\n| `docs/later_dir/` | `docs/b.tsv` (1 行) |\n"
                                "\nこのほかに, 名前を伏せた 2 個があります。\n")
            if text != want:
                bad.append(f"一覧の中身が違う: {text[len(LIST_HEAD):]!r}")
            if word in got[1] or word in text:
                bad.append("伏せる名前が出た")
            # 3. again on top of the first result: nothing to commit, the list is not removed
            expect("2 回目", run("t3", "--unpublished-list", base="t2"), "足した 0, 変えた 0, 消した 0", "差なし", blocked=False)
            if git(tgt, "rev-parse", "t3") != git(tgt, "rev-parse", "t2"):
                bad.append("2 回目に差が出た")
            # 4. over the limit; a malformed limit; under the limit (the hint)
            commit(ROOT, {MAX_PATH: "5\n"})
            expect("上限超え", run("t4", "--unpublished-list"), "上限 5", blocked=True)
            expect("上限超え (試し)", run("t4b", "--unpublished-list", "--allow-unpublished-refs"), blocked=True)
            commit(ROOT, {MAX_PATH: "たくさん\n"})
            expect("上限が読めない", run("t5", "--unpublished-list"), "上限の数を読めない", blocked=True)
            commit(ROOT, {MAX_PATH: "9\n"})
            expect("上限より少ない", run("t6", "--unpublished-list"), "9 から 6 に下げる", blocked=False)
            # 5. what the list never lets through
            for rel, line in (("tools/x.py", "# docs/later.md"), ("tools/CMakeLists.txt", "docs/later.md"),
                              ("docs/c.md", "docs/priv.md"), ("docs/c.md", "docs/mixed/"),
                              ("tools/noext", "docs/later.md")):
                commit(ROOT, {rel: line + "\n"})
                expect(f"載せられない参照 {rel}", run("t7", "--unpublished-list"), "一覧に載せられない参照が 1 か所", blocked=True)
                commit(ROOT, {}, drop=[rel])
            # 6. the source must not hold the list; no private words, no list
            commit(ROOT, {LIST_PATH: "x\n"})
            expect("写す側に一覧がある", run("t8", "--unpublished-list"), "写す側には置かない", blocked=True)
            commit(ROOT, {}, drop=[LIST_PATH])
            (tgt / ".git/info/publish-denylist").unlink()
            expect("語の一覧が無い", run("t9", "--unpublished-list"), "検査できない", blocked=True)
    finally:
        ROOT = keep_root
        os.environ.clear()
        os.environ.update(keep_env)
    for b in bad:
        print(f"NG selftest: {b}")
    print(f"PUBLISH_SYNC_SELFTEST {'FAIL' if bad else 'PASS'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
