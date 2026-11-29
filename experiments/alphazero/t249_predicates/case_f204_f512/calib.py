import os
import numpy as np
z=np.load(os.path.expanduser('~/binbo-shogi-data/work/task249/case_task205_F204_task219_F512.npz'))
D=slice(0,30000)
b,a,r,g=[z[k][D].astype(float) for k in ('before','after','ref','gain')]
wr=lambda x:1/(1+np.exp(-x/600))
f=np.load('feat_dev.npz'); X=f['X']; keys=list(f['keys'])
F={k:X[:,i] for i,k in enumerate(keys)}
def rc(x,y):
    rx=np.argsort(np.argsort(x,kind='stable')).astype(float); ry=np.argsort(np.argsort(y)).astype(float); return np.corrcoef(rx,ry)[0,1]
# fit in wr space: find scale s minimizing mean|wr(x/s)-wr(r)|
def best_s(x):
    ss=np.linspace(0.9,1.5,61); e=[np.abs(wr(x/s)-wr(r)).mean() for s in ss]; return ss[int(np.argmin(e))],min(e)
sb,eb=best_s(b); sa,ea=best_s(a)
print('best scale F204',sb,eb,' F512',sa,ea,' raw',np.abs(wr(b)-wr(r)).mean(),np.abs(wr(a)-wr(r)).mean())
gc=np.abs(wr(b/sb)-wr(r))-np.abs(wr(a/sa)-wr(r))
print('calibrated mean gain',gc.mean(),'share>0',(gc>0).mean(),' rc(gc,g)',rc(gc,g))
quiet=-(F['prom_tot']+F['camp_us']+F['camp_them']+F['hand_cnt_tot']/3+F['krank_us']+F['krank_them'])
for nm,x in [('quiet',quiet),('-bighand_them',-F['bighand_them']),('kenemy2_them-kenemy2_us',F['kenemy2_them']-F['kenemy2_us']),('-|mat_diff|',-np.abs(F['mat_diff'])),('gain_us-gain_them',F['gain_us']-F['gain_them']),('-nlegal',-F['nlegal']),('|r|',np.abs(r))]:
    print(f'{nm:28s} raw {rc(x,g):+.4f}  calibrated {rc(x,gc):+.4f}')
np.save('gain_cal_dev.npy',gc)
for lo,hi in [(0,136),(136,300),(300,711),(711,1138),(1138,1608),(1608,9999)]:
    m=(np.abs(r)>=lo)&(np.abs(r)<hi); print(f'|r| [{lo},{hi}) raw {1e3*g[m].mean():+.1f} cal {1e3*gc[m].mean():+.1f}')
