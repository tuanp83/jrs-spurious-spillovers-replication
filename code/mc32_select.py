"""Proposition on variogram selection with noise of fixed variance. Candidates (H, r, lambda) with variogram |Y s|^{2H}/2+r in units of the region; the truth is H=0.5, r, lambda=1.
Regressors (1,x,Wx) with x=LBM+noise sd 0.2. Frequencies of selecting the true element, the true H, the true r; size of the GLS t test at the selected element.
usage: mc32_select.py R"""
import sys
from fgls import *
from scipy import stats
R=int(sys.argv[1]); print("n|r|true element|true H|true r|true lambda|size t true|size t selected")
for r0 in (.01,.04):
    CA=[(H,r,a) for H in (.35,.5,.65) for r in (r0/2,r0,2*r0) for a in (1.,2.)]; i0=CA.index((.5,r0,1.))
    for m in (12,16,24,32,48):
        n=m*m; rng=np.random.default_rng([3232,m,int(1000*r0)]); S=grid(m,2)[0]; W=W_lattice(m,2,"rook"); L=cholesky(lbm_cov(S)+1e-11*np.eye(n),lower=True); x=L@rng.normal(size=(n,R))+.2*rng.normal(size=(n,R)); u=L@rng.normal(size=(n,R))+r0**.5*rng.normal(size=(n,R)); l=np.zeros((len(CA),R)); t=np.zeros((len(CA),R)); X=[np.ones((n,R)),x,W@x]
        for c,(H,r,a) in enumerate(CA):
            D=dist(S*np.array([a**.5,a**-.5])); np.fill_diagonal(D,0); K=-.5*D**(2*H)+2*D.max()**(2*H); K[np.diag_indices(n)]+=r; C=np.linalg.cholesky(K); ld=2*np.log(np.diag(C)).sum(); Z=np.stack([solve_triangular(C,v,lower=True) for v in [u]+X]); M=np.einsum('anr,bnr->rab',Z,Z); A=M[:,1:,1:]; q=M[:,1:,0]; Ai=np.linalg.inv(A); b=np.einsum('rab,rb->ra',Ai,q); s=M[:,0,0]-(b*q).sum(1); l[c]=-.5*ld-.5*np.linalg.slogdet(A)[1]-.5*(n-3)*np.log(s); t[c]=b[:,2]/np.sqrt(s/(n-3)*Ai[:,2,2])
        k=l.argmax(0); P=np.array([CA[j] for j in k]); cr=stats.t.ppf(.975,n-3); print(f"{n}|{r0}|"+"|".join(f"{v:.3f}" for v in (np.mean(k==i0),np.mean(P[:,0]==.5),np.mean(P[:,1]==r0),np.mean(P[:,2]==1),np.mean(abs(t[i0])>cr),np.mean(abs(t[k,np.arange(R)])>cr))),flush=True)
