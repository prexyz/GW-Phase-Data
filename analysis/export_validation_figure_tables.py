#!/usr/bin/env python3
"""Export the current Figure 6 top-left fit and bottom histogram/planar curve."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import brentq
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,default=Path(__file__).resolve().parents[1]/'data/02_transition_scan')
p.add_argument('--output',type=Path,default=Path('validation_figure_tables'))
args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
a=pd.read_csv(args.input/'derived/GW_allN_rho0.csv').query('file==3 and q==25').sort_values('r')
w=pd.read_csv(args.input/'derived/GW_allN_growing_windows.csv').query('N==20 and q==25 and degree==2 and start==10 and floor==0.0001',engine='python').iloc[0]
r=a.r.to_numpy(); y=a.rho.to_numpy()/np.sqrt(.02); e=np.maximum(a.local_se.to_numpy(),w.floor)/np.sqrt(.02);sel=(r>=w.start)&(r<=w.end)
c=np.polynomial.polynomial.polyfit(r[sel],y[sel],2,w=1/e[sel]);xx=np.linspace(10,20.4,300)
pd.DataFrame({'g2_over_gr':r,'rho0_over_sqrt_gr':y,'diagnostic_error':e,'in_fit':sel.astype(int)}).to_csv(args.output/'fig06a_N020_center_data.csv',index=False)
pd.DataFrame({'g2_over_gr':xx,'quadratic_fit':np.polynomial.polynomial.polyval(xx,c)}).to_csv(args.output/'fig06a_N020_center_fit.csv',index=False)
a=np.loadtxt(args.input/'histograms/N120_dist_eigen.txt').reshape(-1,512,10)
gr,g2,g4=a[:,0,:3].T
j=np.flatnonzero(np.isclose(g2/gr,10)&np.isclose(g4/gr**2,5))
assert len(j)==1
j=j[0]; b=a[j];L=np.sqrt((g2[j]+np.sqrt(g2[j]**2+12*g4[j]))/(3*g4[j]))*np.sqrt(gr[j])
pd.DataFrame({'lambda_sqrt_gr':b[:,3]*L,'rho_over_sqrt_gr':b[:,7]/L}).to_csv(args.output/'fig06e_N120_pooled_histogram.csv',index=False)
# Planar density in scaled units (gr=1), directly from S1 solution.
g2,g4,gr=10.,5.,1.; alpha=g4/64;c0=2-g2/8
lns=brentq(lambda l:(c0/2)*(1-np.exp(-l))+alpha*(np.logaddexp(0,l)-np.log(2)-np.exp(-l)*(np.log(2)-np.log1p(np.exp(-l))))-1,1e-12,500)
s=np.exp(lns);b=2*lns; H=c0+2*alpha*np.log(2*s/(1+s)); lam=np.linspace(-1.3,1.3,3001);u=16*lam**2
rho=np.zeros_like(lam);m=(u>1e-15)&(u<b);tau=np.sqrt((s*s-np.exp(u[m]))/np.expm1(u[m]))
rho[m]=16*np.abs(lam[m])*(H/s*tau+2*alpha*(np.arctan(tau)-np.arctan(tau/s)))/(2*np.pi)
rho[u<=1e-15]=2/np.pi*H*np.sqrt(1-s**-2)
pd.DataFrame({'lambda_sqrt_gr':lam,'rho_over_sqrt_gr':rho}).to_csv(args.output/'fig06e_N120_exact_planar_curve.csv',index=False)
