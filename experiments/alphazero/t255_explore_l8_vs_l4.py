# Task 255, after the result (outside the pre-registration, dev data only): does L8 vs L4 disagreement mark the thinned bases?
import sys, numpy as np
sys.path.insert(0, '.')
import t246_more_arms as t246, t250_confirm256 as t250, t254_two_depth as t254, t240_frame_carryover as t240, t244_lowfi_fresh as t244
import t255_l4_g250 as t255
B = 4000
def lv(g):
    G = t254.GROUPS[g]; arms = G['arms']
    am = {n: t240.pair_scores(G['answer'](n)) for n in arms}
    l4 = {n: t246.padded_scores(t246.cheap_chunks(n, 4) if g == 'g246' else t255.l4_chunks(n)) for n in arms}
    l8 = {n: t246.padded_scores(G['l8'](n)) for n in arms}
    l16 = {n: t246.padded_scores(t254.l16_chunks(g, n)) for n in arms}
    d = dict(answer=am, L4=l4, L8=l8, L16=l16)
    keep = np.all([np.isfinite(v) for x in d.values() for v in x.values()], axis=0)
    m = int(keep.sum()); idx = np.random.default_rng(7).integers(0, m, size=(B, m))
    out = {k: t244.arm_boot({n: v[keep] for n, v in x.items()}, idx) for k, x in d.items()}
    return t254.rel(out, t254.NEAR[g]), arms, len(keep) - m
res = {}
for g in ('g246', 'g250'):
    r, arms, drop = lv(g); res[g] = (r, arms)
    print(g, 'dropped', drop)
# c = slope of L8 on L4 within G246 (through origin of near arms)
r, arms = res['g246']
x = np.array([r['L4'][0][n] for n in arms]); y = np.array([r['L8'][0][n] for n in arms])
c = float((x @ y) / (x @ x)); print('c (L8 on L4, G246, through near origin)', round(c, 3))
c16 = float((x @ np.array([r['L16'][0][n] for n in arms])) / (x @ x)); print('c16 (L16 on L4, G246)', round(c16, 3))
for g in ('g246', 'g250'):
    r, arms = res[g]
    print(f'--- {g}')
    for n in arms:
        a, a4, a8, a16 = (r[k][0][n] for k in ('answer', 'L4', 'L8', 'L16'))
        d8 = r['L8'][1][n] - c * r['L4'][1][n]; d16 = r['L16'][1][n] - c16 * r['L4'][1][n]
        z8 = (a8 - c * a4) / max(np.std(d8), 1e-9); z16 = (a16 - c16 * a4) / max(np.std(d16), 1e-9)
        print(f'{n[:28]:28s} ans {a:+7.1f} L4 {a4:+7.1f} L8 {a8:+7.1f} L16 {a16:+7.1f} | L8-cL4 {a8-c*a4:+6.1f} (se {np.std(d8):4.1f}, z {z8:+5.2f}) | L16-c16L4 {a16-c16*a4:+6.1f} (z {z16:+5.2f})')
