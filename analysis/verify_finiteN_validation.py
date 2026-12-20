#!/usr/bin/env python3
"""Recalculate the 65-point full-matrix/reduced-measure comparison in Sec. 8.3."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input', type=Path,default=Path(__file__).resolve().parents[1]/'data/03_finiteN_validation')
parser.add_argument('--output',type=Path,default=Path('finiteN_validation'))
args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
mat=np.genfromtxt(args.input/'hmc_osc_fine.txt',usecols=(0,1,5,6,7,8,9,10))
eig=np.loadtxt(args.input/'top_scan_g4_5.txt')
rows=[]
for N in (20,26,34,42,50):
 for r in mat[mat[:,0]==N]:
  found=eig[(eig[:,0]==N)&(abs(eig[:,1]-r[1])<1e-9)&(eig[:,15]==2)]
  if not len(found):continue
  if len(found)!=1:raise ValueError('Duplicate eigenvalue simulation point')
  e=found[0]
  for k,d in enumerate((.025,.05,.1)):
   a,b=r[2+2*k:4+2*k]
   c,f=e[4+2*k:6+2*k]
   rows.append(dict(N=N,g2_over_gr=r[1],bin_halfwidth_scaled=d,rho0_matrix=a,error_matrix=b,rho0_eigenvalue=c,error_eigenvalue=f,
                    standardized_residual=(a-c)/np.hypot(b,f)))
out=pd.DataFrame(rows)
res=out.groupby('bin_halfwidth_scaled').standardized_residual.agg(count='count',mean='mean',mean_square=lambda z:np.mean(z*z)).reset_index()
assert len(out)==195 and (res['count']==65).all()
out.to_csv(args.output/'matched_points.csv',index=False)
res.to_csv(args.output/'summary.csv',index=False)
print(res.to_string(index=False))
