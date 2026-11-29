import os
import numpy as np
z=np.load(os.path.expanduser('~/binbo-shogi-data/work/task249/case_task205_F204_task219_F512.npz'))
wr=lambda x:1/(1+np.exp(-x/600))
def rc(x,y):
    rx=np.argsort(np.argsort(x)).astype(float); ry=np.argsort(np.argsort(y)).astype(float); return np.corrcoef(rx,ry)[0,1]
for nm,sl in [('dev',slice(0,30000)),('test',slice(50000,100000))]:
    b,a,r,g=[z[k][sl].astype(float) for k in ('before','after','ref','gain')]
    eb=np.abs(wr(b)-wr(r)).mean(); ea=np.abs(wr(a)-wr(r)).mean()
    ebc=np.abs(wr(b/1.29)-wr(r)).mean(); eac=np.abs(wr(a/1.30)-wr(r)).mean()
    d=a-b; m=np.abs(d)>150; up=d[m]>0; win=g[m]>0
    print(f'{nm}: mean gain {g.mean():+.4f} share>0 {(g>0).mean():.3f} | raw err F204 {eb:.5f} F512 {ea:.5f} ({(ea/eb-1)*100:+.1f}%) | scale-calibrated (÷1.29/÷1.30 from dev) F204 {ebc:.5f} F512 {eac:.5f} ({(eac/ebc-1)*100:+.1f}%)')
    print(f'   rc(gain, |b|-|a|) {rc(np.abs(b)-np.abs(a),g):+.3f}; slope on ref F204 {np.polyfit(r,b,1)[0]:.3f} F512 {np.polyfit(r,a,1)[0]:.3f}; mean r-b {np.mean(r-b):+.1f} r-a {np.mean(r-a):+.1f}')
    print(f'   |a-b|>150: n={m.sum()} F512 closer when F512 higher {win[up].mean():.3f} (n={up.sum()}), when lower {win[~up].mean():.3f}; corr(a-b, r-b) {np.corrcoef(d,r-b)[0,1]:.3f}')
