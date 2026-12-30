import subprocess, sys, os
eng, evaldir = sys.argv[1], sys.argv[2]
GAME = "7g7f 3c3d 2g2f 4c4d 3i4h 3a4b 5g5f 4b4c 4i5h 2b3c 6g6f 8b2b 5h6g 5a6b 6i7h 6b7b".split()
ALT = "2g2f 8c8d 2f2e 8d8e 7g7f 4a3b 6i7h 8e8f 8g8f 8b8f 2e2d 2c2d 2h2d P*2c 2d2f 8f8b".split()
def run(script):
    p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=os.path.dirname(eng))
    def send(s): p.stdin.write(s + "\n"); p.stdin.flush()
    def until(tok):
        last = None
        while True:
            l = p.stdout.readline()
            if not l: raise RuntimeError("engine ended")
            if l.startswith("info") and " score " in l and " depth 9 " in l: last = l
            if l.startswith(tok): return last
    send("usi"); until("usiok")
    for o in (f"EvalDir value {evaldir}", "Threads value 1", "USI_Hash value 64", "BookFile value no_book"):
        send("setoption name " + o)
    send("isready"); until("readyok"); send("usinewgame")
    out = []
    for moves, keep in script:
        send("position startpos moves " + " ".join(moves)); send("go depth 9")
        l = until("bestmove")
        if keep:
            t = l.split(); out.append((t[t.index("score") + 1], t[t.index("score") + 2], t[t.index("nodes") + 1]))
    send("quit"); p.wait()
    return out
for n in (8, 12, 16):
    target = GAME[:n]
    fresh = run([(target, True)])
    twice = run([(target, True), (target, True)])
    game = run([(GAME[:k], False) for k in range(1, n)] + [(target, True)])
    other = run([(ALT[:k], False) for k in range(1, 17)] + [(target, True)])
    print(f"TT_DEMO ply {n}: fresh {fresh}  twice {twice}  after_own_game {game}  after_other_game {other}")
