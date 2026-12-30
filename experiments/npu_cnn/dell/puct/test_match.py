"""Checks of match.py's rules with scripted engines (no net). usage: python test_match.py -> prints TEST_MATCH ok"""

import match


class Scripted:
    def __init__(self, moves, go="nodes 1", wall=0.0):
        self.moves, self.i, self.spec, self.wall = moves, 0, {"go": go}, wall

    def send(self, s):
        pass

    def go(self, position):
        m = self.moves[self.i % len(self.moves)]
        self.i += 1
        return m, {"wall": self.wall}


# 1. king shuffles: the start position occurs for the 4th time after 12 moves -> draw there, not after 4 moves
res, reason, plies, _, _ = match.play("startpos", Scripted(["5i5h", "5h5i"]), Scripted(["5a5b", "5b5a"]), 320)
assert (res, reason, plies) == (0.5, "repetition", 12), (res, reason, plies)

# 2. a move slower than 1.5 x byoyomi + 0.05 s loses on time (black here)
res, reason, plies, _, _ = match.play("startpos", Scripted(["7g7f"], go="byoyomi 100", wall=0.25), Scripted(["3c3d"]), 320)
assert (res, reason, plies) == (0.0, "time", 0), (res, reason, plies)

# 3. an illegal move loses
res, reason, _, _, _ = match.play("startpos", Scripted(["7g7e"]), Scripted(["3c3d"]), 320)
assert res == 0.0 and reason.startswith("illegal"), (res, reason)

# 4. max ply is a draw only when the game is not already decided
res, reason, plies, _, _ = match.play("startpos", Scripted(["2h1h", "1h2h", "2h3h", "3h2h"]), Scripted(["8b9b", "9b8b", "8b7b", "7b8b"]), 6)
assert (res, reason) == (0.5, "max_ply"), (res, reason, plies)

# 5. summary: a sweep is not reported with a zero-width interval
rows = [{"score_a": 1.0, "opening": g // 2} for g in range(40)]
txt = match.summary(rows, "a")
assert "+inf" in txt and "[+" in txt and "+inf, +inf" not in txt, txt
print("TEST_MATCH ok;", txt)
