"""True effects and a persistent error: y=(I-rho0 W)^{-1}(b0 x+t0 Wx+u). SLX, SAR-2SLS, SAR-QML and SDM-QML against the limits.
usage: mc7_true_effects.py"""
import numpy as np
from lib import *
R=1000; rng=np.random.default_rng(2027)
def spec(W): w,V=np.linalg.eig(W); return np.real(w)
def qml(y,Wy,X,lam):
    """concentrated Gaussian likelihood on a grid refined around the maximum; X list of regressors; returns rho, coefficients"""
    n,R=y.shape; c=lambda a:a-a.mean(0); Z=np.stack([c(x) for x in X]); A=np.einsum('anr,bnr->rab',Z,Z)
    P=lambda v:np.linalg.solve(A,np.einsum('anr,nr->ra',Z,c(v))[...,None])[...,0]; res=lambda v,b:c(v)-np.einsum('anr,ra->nr',Z,b)
    b0,b1=P(y),P(Wy); e0,e1=res(y,b0),res(Wy,b1); s=[(e0*e0).mean(0),(e0*e1).mean(0),(e1*e1).mean(0)]
    ld=lambda r:np.log(1-r[...,None]*lam).mean(-1); f=lambda r,ldr:ldr-.5*np.log(s[0]-2*r*s[1]+r*r*s[2])
    u=np.linspace(-.69,16,700); g=np.where(True,1-np.exp(-u),0); G=ld(g)[:,None]; k=f(g[:,None],G).argmax(0)
    lo,hi=u[np.maximum(k-1,0)],u[np.minimum(k+1,len(u)-1)]
    for _ in range(3):
        T=np.linspace(lo,hi,13); r=1-np.exp(-T); k=f(r,ld(r)).argmax(0); j=np.arange(R); lo,hi=T[np.maximum(k-1,0),j],T[np.minimum(k+1,12),j]
    r=1-np.exp(-(lo+hi)/2); return r,(b0-r[:,None]*b1).T
def consts(name,d,r0,b0,t0,N=240):
    """limit constants by applying the covariance kernel -|r|/2 on a torus-free grid: moments gamma_AB(0) with A,B polynomials in w"""
    import itertools
    st=stencil(name); w={k:1/len(st) for k in st}; z=(0,)*d
    def conv(a,b):
        o={}
        for k,v in a.items():
            for l,u in b.items(): q=tuple(i+j for i,j in zip(k,l)); o[q]=o.get(q,0)+v*u
        return o
    def sub(a): o=dict(a); o[z]=o.get(z,0)-1; return o
    def gam(a,b):
        K=np.array(list(a),float);L=np.array(list(b),float);return -.5*np.array(list(a.values()))@np.linalg.norm(L[None]-K[:,None],axis=2)@np.array(list(b.values()))
    w2=conv(w,w);A=sub(w);B=sub(w2); Q=np.array([[gam(A,A),gam(A,B)],[gam(A,B),gam(B,B)]]); nr=lambda a:.5*sum(v*np.linalg.norm(k) for k,v in a.items()); al=np.array([nr(w),nr(w2)])
    # transfer function (b0+t0 w)/(1-r0 w): y = level + sum_t c_t w^t ; c_0=b0, c_t=r0^(t-1)(t0+b0 r0)
    T=1 if r0==0 else 40; pw={z:1.}; r=np.zeros(2); bs=0.
    for t in range(0,T+2):
        ct=b0 if t==0 else (t0+b0*r0)*(r0**(t-1) if (r0 or t==1) else 0.)
        bs+=ct*gam(A,conv(pw,A)); nx=conv(pw,w); C=sub(nx); r+=ct*np.array([gam(A,C),gam(B,C)]); pw=nx
    return Q,al,r,bs/Q[0,0]
if __name__=="__main__":
    print("design|n|rho|b|theta|2SLS q25|q50|q75|limit q25|q50|q75|med dATI|SAR-QML rho|beta|ADI|med dATI|SDM rho|b|theta|bstar|ADI|AII|med dATI|limit AII spread med|chat|")
    for name,d,ms in (("rook",2,(16,32,64)),("nn1",1,(200,800,3200))):
        for m in ms:
            S,_=grid(m,d); n=len(S); W=W_lattice(m,d,name); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True); x=L@rng.normal(size=(n,R)); u=L@rng.normal(size=(n,R)); Wx=W@x; W2x=W@Wx; lam=spec(W); c=lambda a:a-a.mean(0); cu=(c(x)*c(u)).sum(0)/(c(x)**2).sum(0); md=np.median
            for r0,b0,t0 in ((0,0,0),(0,1,0),(0,1,.5),(.5,1,0)):
                y=np.linalg.solve(np.eye(n)-r0*W,b0*x+t0*Wx+u) if r0 else b0*x+t0*Wx+u; Wy=W@y; tot=(b0+t0+cu)/(1-r0); o=[]
                Q,al,r,bs=consts(name,d,r0,b0,t0)
                if t0==0:
                    bt,_=tsls_batch(y,Wy,[x],[Wx,W2x]); g=cu[:,None]*al/(1-r0)+r; Qi=np.linalg.inv(Q); lim=r0+cu*(g@Qi@al)/np.einsum('ra,ab,rb->r',g,Qi,g)
                    o+=[*np.percentile(bt[:,0],[25,50,75]),*np.percentile(lim,[25,50,75]),md(abs(bt[:,1]/(1-bt[:,0])-tot))]
                else: o+=[np.nan]*7
                rs,bb=qml(y,Wy,[x],lam); g0=(1/(1-rs[:,None]*lam)).mean(1); o+=[md(rs),md(bb[0]),md(bb[0]*g0),md(abs(bb[0]/(1-rs)-tot))]
                rs,bb=qml(y,Wy,[x,Wx],lam); g0=(1/(1-rs[:,None]*lam)).mean(1); g1=(lam/(1-rs[:,None]*lam)).mean(1); ad=bb[0]*g0+bb[1]*g1; at=(bb[0]+bb[1])/(1-rs); o+=[md(rs),md(bb[0]),md(bb[1]),bs,md(ad),md(at-ad),md(abs(at-tot)),md(abs(at-ad-(tot-bs))),md(abs(cu))]
                print(f"{name}|{n}|{r0}|{b0}|{t0}|"+"|".join(f"{v:.3f}" for v in o),flush=True)
