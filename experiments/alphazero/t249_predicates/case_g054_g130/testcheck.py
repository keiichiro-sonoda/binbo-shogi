import os
import numpy as np, cshogi
z=np.load(os.path.expanduser('~/binbo-shogi-data/work/task249/case_task228_base_g054_task228_base_g130.npz'))
S=slice(50000,100000)
b,a,r,g=[z[k][S].astype(float) for k in ('before','after','ref','gain')]
F=np.load('f_test.npz'); keys=list(F['keys']); X=F['X']; K={k:X[:,j] for j,k in enumerate(keys)}
wr=lambda x: 1/(1+np.exp(-x/600))
sfens=open(os.path.expanduser('~/binbo-shogi-data/work/task249/neurons_task219_F512_sfens.txt')).read().split('\n')[50000:100000]
q=(K['hand_cnt_tot']<=2)&(K['nboard_tot']>=34)
nf=np.zeros(len(b))
for i in np.where(q)[0]:
    for sq,p in enumerate(cshogi.Board(sfens[i]).pieces):
        f=sq//9+1
        if p==6 and f>=5: nf[i]+=1
        if p==22 and f<=5: nf[i]+=1
A=q&(nf==0); T=q&(nf>=1)
print('S1 n',A.sum(),T.sum(),'mean|b-r| aiibisha',np.abs(b-r)[A].mean().round(),'taikou',np.abs(b-r)[T].mean().round(),'|a-r|',np.abs(a-r)[A].mean().round(),np.abs(a-r)[T].mean().round())
print('   gain aiibisha',g[A].mean().round(4),'taikou',g[T].mean().round(4),'| share>500 in taikou b',np.mean(np.abs(b[T])>500).round(3),'a',np.mean(np.abs(a[T])>500).round(3),'r',np.mean(np.abs(r[T])>500).round(3))
kd=K['kgs2_us']-K['kgs2_them']
print('S2 quiet slope dkgs2 b a r',[round(np.polyfit(kd[q],y[q],1)[0]) for y in (b,a,r)])
e=K['hand_cnt_tot']>=8
m=e&((K['katt1_them']-K['katt1_us'])>=2)&(K['mat_diff']<=-3)
print('S3 n',m.sum(),'median b a r',np.median(b[m]),np.median(a[m]),np.median(r[m]),'means',b[m].mean().round(),a[m].mean().round(),r[m].mean().round())
ka=K['katt1_us']-K['katt1_them']
print('S4 end slope katt1(us-them) b a r',[round(np.polyfit(ka[e],y[e],1)[0],1) for y in (b,a,r)])
m=K['krank_us']>=6; print('S5 krank_us>=6 n',m.sum(),'mean gain',g[m].mean().round(4),'imp',np.mean(g[m]>0).round(2))
m=K['mat_diff']>=16; print('   mat_diff>=16 n',m.sum(),'mean b-r',(b-r)[m].mean().round(),'a-r',(a-r)[m].mean().round())
mid=(~q)&(K['hand_cnt_tot']<8)
for nm,mm in [('quiet',q),('mid',mid),('end',e)]:
    sb=np.polyfit(b[mm],r[mm],1); sa=np.polyfit(a[mm],r[mm],1)
    print(f"S6 {nm}: corr b {np.corrcoef(b[mm],r[mm])[0,1]:.3f} a {np.corrcoef(a[mm],r[mm])[0,1]:.3f} | raw err b {np.abs(wr(b[mm])-wr(r[mm])).mean():.4f} a {np.abs(wr(a[mm])-wr(r[mm])).mean():.4f} | recal b {np.abs(wr(np.polyval(sb,b[mm]))-wr(r[mm])).mean():.4f} a {np.abs(wr(np.polyval(sa,a[mm]))-wr(r[mm])).mean():.4f}")
print('overall test mean gain',g.mean().round(4),'share improved',np.mean(g>0).round(3))
