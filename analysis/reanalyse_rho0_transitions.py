#!/usr/bin/env python3
"""Paper I, section 8.2: extract rho(0), grow windows and extrapolate in 1/N.
Original analysis with input paths and output location adapted for the data
release. Historical digitized reference is used only in diagnostics; no
analytical curve or reference transition point selects a fit window.
"""

import numpy as np,pandas as pd
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import argparse
parser=argparse.ArgumentParser(description="Reanalyse archived HMC transition histograms (no simulation).")
parser.add_argument("--input",type=Path,default=Path(__file__).resolve().parents[1]/"data/02_transition_scan")
parser.add_argument("--output",type=Path,default=Path("reconstructed_transitions"))
args=parser.parse_args()
P=args.input
OUT=args.output
OUT.mkdir(parents=True,exist_ok=True)
mapping={2:120,3:20,4:24,5:30,6:40,7:60}
def exact(q): return 8+q/4*np.arccosh(np.exp(32/q))
def read():
 rows=[]
 for i in range(2,8):
  a=np.loadtxt(P/'histograms'/f'N{mapping[i]:03d}_dist_eigen.txt').reshape(-1,512,10)
  assert np.all(a[:,:,:3]==a[:,0:1,:3])
  for b in a:
   gr,g2,g4=b[0,:3]; L=np.sqrt((g2+np.sqrt(g2*g2+12*g4))/(3*g4))
   ix=np.argsort(abs(b[:,3]))[:6]; z=b[ix,3]; X=np.c_[np.ones(6),z*z]; y=b[ix,7]/L
   c=np.linalg.lstsq(X,y,rcond=None)[0]; res=y-X@c
   e=np.sqrt(np.linalg.inv(X.T@X)[0,0]*(res@res)/4)
   rows.append((i,round(g4/gr**2),round(g2/gr,8),c[0],e))
 return pd.DataFrame(rows,columns=['file','q','r','rho','local_se'])
def fit(r,y,e,deg=2):
 m=r.mean(); X=np.vander(r-m,deg+1,increasing=True); A=X/e[:,None]; c=np.linalg.lstsq(A,y/e,rcond=None)[0]; cov=np.linalg.inv(A.T@A); res=y-X@c
 chi=np.sum((res/e)**2)/(len(r)-deg-1); cov*=max(1,chi)
 roots=np.roots(c[::-1]); roots=roots[np.abs(roots.imag)<1e-8].real
 roots=roots[(roots+m>=r[-1]-.25)&(roots+m<=r[-1]+6)]
 roots=roots[np.polynomial.polynomial.polyval(roots,np.arange(1,deg+1)*c[1:])<0]
 if not len(roots): return None
 z=min(roots); slope=np.polynomial.polynomial.polyval(z,np.arange(1,deg+1)*c[1:]); j=z**np.arange(deg+1)/slope
 return dict(root=z+m,se=np.sqrt(j@cov@j),R=(z+m)*c[2]/slope if deg>=2 else 0,chi=chi,c=c,cov=cov,m=m)
def grow(a,start,k=6,deg=2,floor=.001):
 r=a.r.to_numpy(); y=a.rho.to_numpy(); e=np.maximum(a.local_se.to_numpy(),floor)
 lo=np.searchsorted(r,start); n=lo+k
 if n>len(r): return
 while n<len(r):
  # prediction works even if early root distant
  u=r[lo:n]; m=u.mean(); X=np.vander(u-m,deg+1,increasing=True); A=X/e[lo:n,None]; c=np.linalg.lstsq(A,y[lo:n]/e[lo:n],rcond=None)[0]; cov=np.linalg.inv(A.T@A); chi=np.sum(((y[lo:n]-X@c)/e[lo:n])**2)/(len(u)-deg-1); cov*=max(1,chi)
  v=(r[n]-m)**np.arange(deg+1); zz=(y[n]-v@c)/np.sqrt(e[n]**2+v@cov@v)
  if zz>3 or y[n]<.02*y[lo]:break
  n+=1
 f=fit(r[lo:n],y[lo:n],e[lo:n],deg)
 if f is None:return
 return dict(start=r[lo],end=r[n-1],n=n-lo,root=f['root'],se=f['se'],R=f['R'],chi=f['chi'],next_r=r[n] if n<len(r) else np.nan,next_z=zz if n<len(r) else np.nan,degree=deg,floor=floor)
def main():
 d=read(); rows=[]
 for (i,q),a in d.groupby(['file','q']):
  a=a.sort_values('r')
  for start in a.r:
   for deg in [1,2,3]:
    f=grow(a,start,6,deg)
    if f:rows.append(dict(file=i,q=q,**f))
 s=pd.DataFrame(rows)
 return d,s

p=OUT
old=pd.read_csv(P/'derived/GW_allN_historical_reference.csv')
d=read()
rows=[]
for (i,q),a in d.groupby(['file','q']):
 a=a.sort_values('r')
 for fl in [.00005,.0001,.0002,.0005]:
  for start in a.r:
   for deg in [1,2,3]:
    f=grow(a,start,6,deg,fl)
    if f:rows.append(dict(file=i,q=q,**f))
s=pd.DataFrame(rows); s['N']=s.file.map(mapping)
old['q']=old.g4_over_gr2;old['old_root']=exact(old.q)+old.residual
t=s[(s.degree==2)&(s.floor==.0001)&(s.start==10)].merge(old[['N','q','old_root','sigma_digitized']],on=['N','q'])
print(t[['N','q','root','old_root','end','next_z']].round(3).to_string(index=False))
# compare assignment using baseline 
from scipy.optimize import linear_sum_assignment
base=s[(s.degree==2)&(s.floor==.0001)&(s.start==10)].copy()
cost=np.array([[np.sqrt(np.mean((base[base.file==i].sort_values('q').root.values-old[old.N==n].sort_values('q').old_root.values)**2)) for n in [20,24,30,40,60,120]] for i in range(2,8)])
print(cost.round(3))
print(linear_sum_assignment(cost))
# robust window selection: choose start floor(root)-8, shifts -2..+1; exclude extrapolating more than 3 grid spacings, root beyond last, no invalid seed, use median over starts and floors.
# baseline window sensitivity vs ensemble
b=base.set_index(['N','q'])
out=[]
for (n,q),a in s.groupby(['N','q']):
 ref=b.loc[n,q].root
 start=max(10 if n==120 else 0,np.floor(ref)-8)
 v=a[(a.degree==2)&(a.start>=start-2)&(a.start<=start+1)&(a.root-a.end<=3)&(a.root>=a.end)&(a.n>=6)]
 # Require continuation test triggered, and positive tail or density floor; end before rounded
 if len(v)==0:
  print('empty',n,q);continue
 primary=v[(v.floor==.0001)&(v.start==start)]
 med=v.root.median()
 # central estimate median, error conditional median, systematic RMS relative to median (not probabilistic)
 se=v.se.median(); sys=np.sqrt(np.mean((v.root-med)**2))
 out.append(dict(N=n,q=q,root=med,conditional=se,window_rms=sys,combined=np.hypot(se,sys),lo=v.root.min(),hi=v.root.max(),count=len(v),start=start,base=ref,base_se=b.loc[n,q].se,R=v.R.median()))
imp=pd.DataFrame(out).merge(old[['N','q','old_root','sigma_digitized']],on=['N','q'])
print(imp.round(4).to_string(index=False))
oldres=np.array([-.00589414,-.01283860,.01776428,-.02052196,.00898599,.01103261,.01417648,-.02527139,-.02518562,.01151947])
olderr=np.array([.01055956,.01069166,.01512102,.01806790,.01864170,.01971072,.01685698,.02197947,.01592514,.01862777])
def ex(a,root,err,deg=1):
 u=1/a.N.values; y=a[root].values; e=a[err].values
 X=np.vander(u,deg+1,increasing=True); A=X/e[:,None]; c=np.linalg.lstsq(A,y/e,rcond=None)[0]; cov=np.linalg.inv(A.T@A); chi=sum(((y-X@c)/e)**2)/(len(u)-deg-1)
 return c[0],np.sqrt(cov[0,0]*max(1,chi)),chi,c[1]
rr=[]
for q,a in imp.groupby('q'):
 for label,r,e,deg,cut in [('baseline','base','base_se',1,False),('ensemble','root','combined',1,False),('ensemble_no60high','root','combined',1,True),('ensemble_quadratic','root','combined',2,False)]:
  aa=a[~((a.N==60)&(q>=40))] if cut else a
  z,se,chi,A=ex(aa,r,e,deg)
  rr.append(dict(q=q,method=label,root=z,residual=z-exact(q),se=se,chi=chi,A=A))
lim=pd.DataFrame(rr);print(lim.pivot(index='q',columns='method',values='residual').round(4));print(lim.pivot(index='q',columns='method',values='se').round(4))
for label,a in lim.groupby('method'):
 w=1/a.se**2;print(label, np.sum(w*a.residual)/sum(w),1/np.sqrt(sum(w)),sum(w*a.residual**2),np.sqrt(np.mean(a.residual**2)))
print('historical match rms',np.sqrt(np.mean((imp.root-imp.old_root)**2)), 'within combined',sum(abs(imp.root-imp.old_root)<=np.hypot(imp.combined,imp.sigma_digitized)))
print('median error',imp[['conditional','window_rms','combined','sigma_digitized']].median())
# save analysis and fully reproducible driver
d.to_csv(p/'GW_allN_rho0.csv',index=False);s.to_csv(p/'GW_allN_growing_windows.csv',index=False);imp.to_csv(p/'GW_allN_transition_points.csv',index=False);lim.to_csv(p/'GW_allN_planar_limits.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(9,4.8))
a=lim[lim.method=='ensemble']
ax.errorbar(a.q-.45,oldres,yerr=olderr,fmt='o',label='Historical extrapolation')
ax.errorbar(a.q,a.residual,yerr=a.se,fmt='s',label='Growing-window ensemble')
a=lim[lim.method=='baseline'];ax.errorbar(a.q+.45,a.residual,yerr=a.se,fmt='^',label='Fixed start, growing window')
ax.axhline(0,color='black',lw=1,ls='--');ax.set(xlabel=r'$q=g_4/g_r^2$',ylabel=r'$r_\infty-r_{\rm HCIZ}$');ax.legend();fig.tight_layout();fig.savefig(p/'GW_allN_planar_comparison.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True)
for (n,a),ax in zip(imp.groupby('N'),axs.flat):
 ax.errorbar(a.q-.3,a.old_root-exact(a.q),yerr=a.sigma_digitized,fmt='o',label='Historical')
 ax.errorbar(a.q+.3,a.root-exact(a.q),yerr=a.combined,fmt='s',label='Reconstructed')
 ax.set_title(f'N={n}');ax.grid(alpha=.2)
axs[0,0].legend();fig.supxlabel('q');fig.supylabel('Finite-N residual');fig.tight_layout();fig.savefig(p/'GW_allN_finite_comparison.png',dpi=180);plt.close(fig)
# use inspect source for reproducibility? notebook input cell strings available

# Refresh manuscript plotting tables from the reconstructed results.
fd=OUT
imp['residual']=imp.root-exact(imp.q)
imp[['N','q','residual','combined']].to_csv(fd/'hmc_low_g4_reconstructed.csv',index=False)
lim.loc[lim.method=='ensemble',['q','residual','se']].to_csv(fd/'hmc_large_N_reconstructed.csv',index=False)
