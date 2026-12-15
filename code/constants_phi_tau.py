"""Constants quoted in the text: phi_W (Section 4) and tau(rho)."""
import sys; sys.path.insert(0,'.')
from lib import *
def phi(name):
    P=np.array(stencil(name),float); K=len(P); w={tuple(p):1/K for p in P}
    def conv(a,b):
        o={}
        for k,v in a.items():
            for l,u in b.items(): q=tuple(i+j for i,j in zip(k,l)); o[q]=o.get(q,0)+v*u
        return o
    z=(0,)*P.shape[1]; A=dict(w); A[z]=A.get(z,0)-1; B=conv(w,A)
    g=lambda a,b:-.5*np.array(list(a.values()))@np.linalg.norm(np.array(list(a),float)[:,None]-np.array(list(b),float)[None],axis=2)@np.array(list(b.values()))
    return g(A,B)/g(A,A)
for s in ("nn1","rook","queen","six"): print(s,round(phi(s),4))
rng=np.random.default_rng(5)
for k in (4,6,10):
    o=[]
    for _ in range(40):
        S=rng.uniform(size=(1000,2)); W=W_knn(S,k); D=dist(S); np.fill_diagonal(D,0); A=W-np.eye(1000); K=-.5*A@D@A.T; o.append(np.einsum('ij,ij->',W,K)/np.trace(K))
    print("knn",k,np.mean(o).round(4))

# tau(rho) of equation (taurho)
q=(np.arange(2000)+.5)/2000*np.pi*2-np.pi; c=np.cos(q)
for nm,wh,w2 in (("rook",(c[:,None]+c[None])/2,.25),("queen",((1+2*c)[:,None]*(1+2*c)[None]-1)/8,.125)):
    for r in (.25,.5,.74,.75,.76,.9):
        G=(wh/(1-r*wh)).mean(); print(nm,r,round((G*(1+r*r*w2)+r*w2)/((1-r)*(1-(1-r)*G)),3))
