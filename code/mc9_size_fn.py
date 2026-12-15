"""LBM-GLS t statistics and residual sums of squares, as in mc9_size.py"""
import numpy as np
def gls(Y,Xs,Li):
    n=len(Y); o=Li@np.ones(n); p=lambda V:V-np.outer(o,o@V)/(o@o); y=p(Li@Y); Z=np.stack([p(Li@x) for x in Xs]); A=np.einsum('anr,bnr->rab',Z,Z); c=np.einsum('anr,nr->ra',Z,y); Ai=np.linalg.inv(A); B=np.einsum('rab,rb->ra',Ai,c); e=y-np.einsum('anr,ra->nr',Z,B); rss=(e**2).sum(0); return (B/np.sqrt(rss[:,None]/(n-len(Xs)-1)*np.einsum('raa->ra',Ai))).T,rss
