import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from experiments.dedup.count_dups import position_hash, REC
path = sys.argv[1]
size = os.path.getsize(path); fd = os.open(path, os.O_RDONLY)
parts = []; pos = 0; B = 4_000_000 * REC
while pos < size:
    t0 = time.monotonic(); n = min(B, size - pos); buf = os.pread(fd, n, pos)
    os.posix_fadvise(fd, pos, n, os.POSIX_FADV_DONTNEED); pos += n
    parts.append(np.frombuffer(buf, np.uint8).reshape(-1, REC))
    sp = n / 150e6 - (time.monotonic() - t0)
    if sp > 0: time.sleep(sp)
rec = np.concatenate(parts); del parts
h = position_hash(rec)
order = np.argsort(h, kind="stable"); hs = h[order]
first = np.ones(len(hs), bool); first[1:] = hs[1:] != hs[:-1]
start = np.flatnonzero(first); count = np.diff(np.append(start, len(hs)))
gid = np.cumsum(first) - 1
multi = count[gid] > 1
rows = order[multi]; g = gid[multi]; r = rec[rows]
# 1. hash collisions: same hash but different 32 bytes
same_as_prev = np.zeros(len(rows), bool); same_as_prev[1:] = g[1:] == g[:-1]
diff_bytes = (r[1:, :32] != r[:-1, :32]).any(axis=1)
out = {"rows": int(len(rec)), "rows_in_repeated_groups": int(len(rows)),
       "hash_collisions": int((same_as_prev[1:] & diff_bytes).sum())}
score = np.ascontiguousarray(r[:, 32:34]).view("<i2").ravel().astype(np.int64)
move = np.ascontiguousarray(r[:, 34:36]).view("<u2").ravel()
ply = np.ascontiguousarray(r[:, 36:38]).view("<u2").ravel().astype(np.int64)
res = r[:, 38].view("i1").astype(np.int64)
cnt = count[g]
# 2. pairs
i = np.flatnonzero((cnt == 2) & ~same_as_prev); j = i + 1
d = np.abs(score[i] - score[j]); p = 1 / (1 + np.exp(-score / 600.0)); dp = np.abs(p[i] - p[j])
def stat(m, name):
    if not m.any(): return {"band": name, "pairs": 0}
    x = d[m]
    return {"band": name, "pairs": int(m.sum()), "same_score": round(float((x == 0).mean()), 4),
            "median": float(np.median(x)), "p75": float(np.percentile(x, 75)), "p90": float(np.percentile(x, 90)),
            "p99": float(np.percentile(x, 99)), "over100": round(float((x > 100).mean()), 4),
            "over300": round(float((x > 300).mean()), 4),
            "median_winprob_diff": round(float(np.median(dp[m])), 4), "p90_winprob_diff": round(float(np.percentile(dp[m], 90)), 4),
            "same_move": round(float((move[i][m] == move[j][m]).mean()), 4),
            "same_ply": round(float((ply[i][m] == ply[j][m]).mean()), 4),
            "same_result": round(float((res[i][m] == res[j][m]).mean()), 4)}
pl = np.minimum(ply[i], ply[j])
out["pairs"] = [stat(np.ones(len(i), bool), "all")] + [stat((pl >= a) & (pl < b), f"ply {a}-{b-1}") for a, b in ((0, 20), (20, 40), (40, 80), (80, 10**6))]
out["pairs_same_ply"] = stat(ply[i] == ply[j], "pairs with equal ply")
out["pairs_diff_ply"] = stat(ply[i] != ply[j], "pairs with different ply")
# 3. groups of 100+ copies: spread inside each group
big = cnt >= 100
_, gb = np.unique(g[big], return_inverse=True); k = np.bincount(gb); s = score[big].astype(float)
mean = np.bincount(gb, s) / k; sd = np.sqrt(np.maximum(np.bincount(gb, s * s) / k - mean ** 2, 0))
out["groups_100plus"] = {"groups": int(len(k)), "rows": int(big.sum()), "median_sd": float(np.median(sd)),
                         "p10_sd": float(np.percentile(sd, 10)), "p90_sd": float(np.percentile(sd, 90)),
                         "median_abs_mean": float(np.median(np.abs(mean)))}
# 4. the largest group
top = g == g[np.argmax(cnt)]
s = score[top]
out["largest_group"] = {"copies": int(top.sum()), "ply_min": int(ply[top].min()), "ply_median": float(np.median(ply[top])),
                        "ply_max": int(ply[top].max()), "score_mean": round(float(s.mean()), 1), "score_sd": round(float(s.std()), 1),
                        "score_p5_p50_p95": [float(np.percentile(s, q)) for q in (5, 50, 95)],
                        "score_min_max": [int(s.min()), int(s.max())], "distinct_scores": int(len(np.unique(s))),
                        "distinct_moves": int(len(np.unique(move[top]))),
                        "results": {int(a): int(b) for a, b in zip(*np.unique(res[top], return_counts=True))}}
print(json.dumps(out, indent=1))
