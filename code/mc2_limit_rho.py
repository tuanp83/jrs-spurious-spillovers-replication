"""Check the limit law sqrt(n)(1-rho_2SLS) * chat/(sy/sx) => N(0, tau^2/q^2) (exact-lattice constants)."""
import numpy as np
from lib import *
rng=np.random.default_rng(2); R=4000
def consts(name,M=24):
    P=np.array(stencil(name),int); d=P.shape[1]; N=np.linalg.norm
    w={tuple(p):1/len(P) for p in P}
    w2={}
    for p in w:
        for q in w: k=tuple(np.add(p,q)); w2[k]=w2.get(k,0)+w[p]*w[q]
    z=(0,)*d; A=dict(w); A[z]=A.get(z,0)-1; B=dict(w2); B[z]=B.get(z,0)-1
    def cov(F,G,r): # h^{-1} Cov(sum F_k x_{i+k}, sum G_l x_{i+r+l}) = -1/2 sum F G |r+l-k|
        return -.5*sum(f*g*N(np.array(r)+np.array(l)-np.array(k)) for k,f in F.items() for l,g in G.items())
    Q=np.array([[cov(A,A,z),cov(A,B,z)],[cov(B,A,z),cov(B,B,z)]])
    a=.5*np.array([sum(f*N(k) for k,f in w.items()),sum(f*N(k) for k,f in w2.items())])
    v=np.linalg.solve(Q,a); q=a@v
    G={}
    for F,c in ((A,v[0]),(B,v[1])):
        for k,f in F.items(): G[k]=G.get(k,0)+c*f
    M={1:60,2:14,3:5}[d]
    t2=sum(cov(G,G,r)*cov(A,A,r) for r in itertools.product(range(-M,M+1),repeat=d))
    return np.sqrt(t2)/q
for d,name,m in ((1,"nn1",3200),(1,"k2",3200),(2,"rook",64),(2,"queen",64),(3,"six",15)):
    S,_=grid(m,d); n=m**d; W=W_lattice(m,d,name); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True)
    Y=L@rng.normal(size=(n,R)); X=L@rng.normal(size=(n,R)); WX=W@X
    c=ols_batch(Y,[X])[0][0]; b,_=tsls_batch(Y,W@Y,[X],[WX,W@WX]); z=np.sqrt(n)*(1-b[:,0])*c
    keep=abs(c)>.1
    print(f"{name} n={n}: theory sd={consts(name):.3f}  MC robust sd (IQR/1.349), |c|>.1: {np.subtract(*np.percentile(z[keep],[75,25]))/1.349:.3f} median={np.median(z[keep]):.3f} corr with c={np.corrcoef(z[keep],abs(c[keep]))[0,1]:.3f}",flush=True)
