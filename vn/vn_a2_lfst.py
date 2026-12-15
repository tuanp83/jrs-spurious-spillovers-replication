"""LFST test of weak dependence of Mueller and Watson (2024, Section 4.3) on the commune map, log light only (Section 7.2)."""
from vn_common import *
from lib import lbm_cov, dist
S01 = (S_km - S_km.min(0)) / (S_km - S_km.min(0)).max(); D = dist(S01); np.fill_diagonal(D, 0)
rng=np.random.default_rng(81); SL=lbm_cov(S01+.5); iu=np.triu_indices(n,1); dd=D[iu][::50]
def crho(r):
    a,b=.01,1e5
    for _ in range(50): c=(a*b)**.5; a,b=(c,b) if np.exp(-c*dd).mean()>r else (a,c)
    return c
c1,c3=crho(.001),crho(.03); CG=np.r_[np.geomspace(c3,c1,12),np.geomspace(c1,20*c1,8)[1:]]; SG=[np.exp(-c*D)/(2*c) for c in CG]; S1=np.exp(-c1*D)/(2*c1); print(f"c.001 {c1:.1f} c.03 {c3:.1f}",flush=True)

def lfst(v,X=None,q=15,B=50000):
    X=np.ones((n,1)) if X is None else np.column_stack([np.ones(n),X]); Q=np.linalg.qr(X)[0]; M=lambda K:(lambda T:T-Q@(Q.T@T))((K-(K@Q)@Q.T)); w,Rr=np.linalg.eigh(M(SL)); Rr=Rr[:,-q:]*n**.5
    O0,OL=Rr.T@S1@Rr,Rr.T@SL@Rr; e=rng.normal(size=(B,q)); ch=np.linalg.cholesky; qf=lambda Z,A:np.einsum('bi,bi->b',Z@np.linalg.inv(A),Z); z0=e@ch(O0).T; a,b=1e-6,1e6
    for _ in range(40):
        g=(a*b)**.5; A=O0+g*g*OL; st=lambda Z:qf(Z,O0)/qf(Z,A); cv=np.quantile(st(z0),.95); pw=np.mean(st(e@ch(A).T)>cv); a,b=(g,b) if pw<.5 else (a,g)
    s=st((Rr.T@v).T)[0]; N=[st(e@ch(Rr.T@K@Rr).T) for K in SG]; cvs=max(np.quantile(N_,.95) for N_ in N); return s,cvs,max(np.mean(N_>=s) for N_ in N),pw
print("LFST: statistic, 5% critical value, p value, power at g"); f3=lambda t:" ".join(f"{a:.3f}" for a in t); print(" y1",f3(lfst(Y["y1"])),flush=True)
for nm,x in X.items(): print(" "+nm,f3(lfst(x))); print(" residual of y1 on",nm,f3(lfst(Y["y1"],x)),flush=True)
