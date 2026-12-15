"""QML of the SAR model and the SDM with a spatially correlated error. Criterion n^-1 ln det(I-rW) -.5 ln RSS_Sigma(r)/n, RSS of (I-rW)y on the regressors in the metric
of the error covariance. known: Sigma = Levy-Brownian covariance, error LBM. feas: variogram (H,tau,nu,A) and rho estimated jointly by (restricted) likelihood.
xlaw: known covariance, regressor of another law (H=.75, iid).
usage: mc17_glsqml.py known | xlaw | feas m R"""
import sys
from fgls import *
from mc7_true_effects import spec,qml
from mc8_fields import fbm
GR=np.r_[np.arange(-.9,.99,.01),.99,.995]
DES=((0.,0.,0.),(0.,1.,0.),(0.,1.,.5),(.5,1.,0.))
def quad(y,Wy,Xs):
    """a0,a1,a2 of RSS(r)=a0-2 r a1+r^2 a2, coefficients of y and Wy"""
    Z=np.stack(Xs); A=np.einsum('anr,bnr->rab',Z,Z); Ai=np.linalg.inv(A); P=lambda v:np.einsum('rab,rb->ra',Ai,np.einsum('anr,nr->ra',Z,v)); b0,b1=P(y),P(Wy); e0,e1=y-np.einsum('anr,ra->nr',Z,b0),Wy-np.einsum('anr,ra->nr',Z,b1); return (e0*e0).sum(0),(e0*e1).sum(0),(e1*e1).sum(0),b0,b1,Ai
def maxrho(a,lam,n):
    """maximize over a grid in rho, refined twice; returns rho, criterion (times n)"""
    f=lambda r:np.log(1-r[...,None]*lam).sum(-1)-.5*n*np.log(a[0]-2*r*a[1]+r*r*a[2]); g=np.r_[np.linspace(-.95,.98,194),1-np.geomspace(.02,1e-6,60)[1:]]; G=np.log(1-g[:,None]*lam).sum(-1)[:,None]-.5*n*np.log(a[0]-2*g[:,None]*a[1]+g[:,None]**2*a[2]); k=G.argmax(0); lo,hi=g[np.maximum(k-1,0)],g[np.minimum(k+1,len(g)-1)]; j=np.arange(len(lo))
    for _ in range(4): T=np.linspace(lo,hi,11); k=f(T).argmax(0); lo,hi=T[np.maximum(k-1,0),j],T[np.minimum(k+1,10),j]
    r=(lo+hi)/2; return r,f(r),f
if __name__=="__main__":
    md=np.median; iq=lambda v:np.subtract(*np.percentile(v,[75,25]))/1.349
    if sys.argv[1] in("known","xlaw"):
        XL=sys.argv[1]=="xlaw"; print("x|n|rho|b|theta|model|QML rho|QML b|QML theta|GLS-QML rho med|disp|n^.5 disp|b med|disp|theta med|disp|LR rej true rho|LR rej rho=0")
        rng=np.random.default_rng(1719 if XL else 1717); R=1000
        for m,xl in [(m,q) for q in (("H75","iid") if XL else ("LBM",)) for m in (16,32,64)]:
            S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"rook"); lam=np.sort(spec(W)); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True); o=solve_triangular(L,np.ones(n),lower=True); p=lambda V:(lambda T:T-np.outer(o,o@T)/(o@o))(solve_triangular(L,V,lower=True)); Lx=L if xl=="LBM" else np.eye(n) if xl=="iid" else cholesky(fbm(S,.75)+1e-11*np.eye(n),lower=True); x,u=Lx@rng.normal(size=(n,R)),L@rng.normal(size=(n,R)); Wx=W@x
            for r0,b0,t0 in DES:
                y=np.linalg.solve(np.eye(n)-r0*W,b0*x+t0*Wx+u); Wy=W@y
                for nm,X in (("SAR",[x]),("SDM",[x,Wx])):
                    if nm=="SAR" and t0: continue
                    rs,bb=qml(y,Wy,X,lam); a=quad(p(y),p(Wy),[p(z) for z in X]); r,l,f=maxrho(a,lam,n); b=a[3]-r[:,None]*a[4]; lr=lambda v:np.mean(2*(l-f(np.full(R,v)))>3.841); c=lambda j,g:g(b[:,j]) if j<b.shape[1] else np.nan
                    v=[md(rs),md(bb[0]),md(bb[1]) if len(bb)>1 else np.nan,md(r),iq(r),n**.5*iq(r),c(0,md),c(0,iq),c(1,md),c(1,iq),lr(r0),lr(0.)]; print(f"{xl}|{n}|{r0}|{b0}|{t0}|{nm}|"+"|".join(f"{z:.3f}" for z in v),flush=True)
    else:
        m,R=int(sys.argv[2]),int(sys.argv[3]); rng=np.random.default_rng([1718,m]); S,_=grid(m,2); n=m*m; W=W_lattice(m,2,"rook"); lam=np.sort(spec(W)); LD=np.log(1-GR[:,None]*lam).sum(1); ch=lambda K:cholesky(K+1e-11*np.eye(n),lower=True); L=ch(lbm_cov(S)); L75=ch(fbm(S,.75)); J={}
        for law in ("LBM","noise","H75"):
            dr=lambda:L75@rng.normal(size=(n,R)) if law=="H75" else L@rng.normal(size=(n,R))+(.1*rng.normal(size=(n,R)) if law=="noise" else 0)
            x,u=dr(),dr()
            for d in DES[1:]:
                y=np.linalg.solve(np.eye(n)-d[0]*W,d[1]*x+d[2]*W@x+u)
                for nm,X in (("SAR",[x]),("SDM",[x,W@x])):
                    if not(nm=="SAR" and d[2]): J[law,d,nm]=dict(Z=[y,W@y]+X,l=np.full((len(GR),R),-np.inf),best=np.full(R,-np.inf),b=np.zeros((R,len(X))),r=np.zeros(R),H=np.zeros(R))
        for par,w,V in kernels(S):
            cache={}; q=1/(w[None]+NG[:,None]); lq=.5*np.log(q).sum(1)
            for j in J.values():
                for z in j["Z"]:
                    if id(z) not in cache: cache[id(z)]=V.T@z
                z=[cache[id(v)] for v in j["Z"]]; K=len(z); M=np.zeros((len(NG),R,K,K))
                for i in range(K):
                    for k in range(i,K): M[:,:,i,k]=M[:,:,k,i]=q@(z[i]*z[k])
                A=M[:,:,2:,2:]; c=M[:,:,2:,:2]; B=np.linalg.solve(A,c); Q=M[:,:,:2,:2]-np.einsum('grka,grkb->grab',c,B); rr=Q[None,:,:,0,0]-2*GR[:,None,None]*Q[None,:,:,0,1]+GR[:,None,None]**2*Q[None,:,:,1,1]
                l=LD[:,None,None]+lq[None,:,None]-.5*np.linalg.slogdet(A)[1][None]-.5*(n-1-K+2)*np.log(rr); lm=l.max(1); j["l"]=np.maximum(j["l"],lm); t=lm.max(0); up=np.where(t>j["best"])[0]
                if len(up): k=lm[:,up].argmax(0); g=l[k,:,up].argmax(1); r=GR[k]; j["best"][up]=t[up]; j["r"][up]=r; j["b"][up]=B[g,up][:,:,0]-r[:,None]*B[g,up][:,:,1]; j["H"][up]=par[2]
        print("n|law|rho|b|theta|model|rho med|disp|b med|disp|theta med|disp|LR rej true rho|LR rej rho=0|median H")
        for (law,d,nm),j in J.items():
            lr=lambda v:np.mean(2*(j["best"]-j["l"][np.abs(GR-v).argmin()])>3.841); b=j["b"]; c=lambda i,g:g(b[:,i]) if i<b.shape[1] else np.nan
            print(f"{n}|{law}|{d[0]}|{d[1]}|{d[2]}|{nm}|"+"|".join(f"{z:.3f}" for z in (md(j["r"]),iq(j["r"]),c(0,md),c(0,iq),c(1,md),c(1,iq),lr(d[0]),lr(0.),md(j["H"]))),flush=True)
