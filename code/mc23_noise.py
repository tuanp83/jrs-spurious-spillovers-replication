"""Local noise of fixed variance: x=X+se e, u=U+sv v with Levy-Brownian X,U (sites scaled so that the fields have unit variance scale). Estimates against the limits of the proposition on local noise.
usage: mc23_noise.py [R]"""
import sys
from lib import *
from mc7_true_effects import qml,spec
from scipy.optimize import brentq
R=int(sys.argv[1]) if len(sys.argv)>1 else 500; md=np.median
q=(np.arange(1200)+.5)/1200*np.pi*2-np.pi; c=np.cos(q); SY={"rook":(c[:,None]+c[None])/2,"queen":((1+2*c)[:,None]*(1+2*c)[None]-1)/8}
print("W|n|se|sv|corr(x,Wx)|noise share r|own weight sample|limit|neighbor weight sample|limit|slope b on chat|slope theta|2SLS rho q25|q50|q75|SAR rho q25|q50|q75|limit q25|q50|q75|med|dif||SDM rho med|limit med|med|dif||direct share SAR|limit|SDM b, theta with b=1, med dev from limit b|theta")
for name in ("rook","queen"):
    wh=SY[name]; G=lambda r:(wh/(1-r*wh)).mean(); w2=1/len(stencil(name)); tau=lambda r:(G(r)*(1+r*r*w2)+r*w2)/((1-r)*(1-(1-r)*G(r)))
    gr=np.r_[0,1-np.logspace(0,-3.5,160)[1:]]; tg=np.array([tau(r) for r in gr]); inv=lambda t:np.interp(np.log(t),np.log(tg[1:]),gr[1:]); sh=np.array([((1-r)/(1-r*wh)).mean() for r in gr])
    for se,sv in ((.2,.2),(.3,.5),(.5,.3)):
        for m in (16,32,64):
            rng=np.random.default_rng([23,m,int(100*se)]); S,_=grid(m,2); n=len(S); W=W_lattice(m,2,name); lam=spec(W); L=cholesky(lbm_cov(S)+1e-12*np.eye(n),lower=True); X,U=L@rng.normal(size=(n,R)),L@rng.normal(size=(n,R)); x=X+se*rng.normal(size=(n,R)); u=U+sv*rng.normal(size=(n,R)); Wx=W@x; Wu=W@u; c_=lambda a:a-a.mean(0); sm=lambda a,b:(c_(a)*c_(b)).mean(0)
            d=Wx-x; sxx,sxd,sdd=sm(x,x),sm(x,d),sm(d,d); cu=sm(x,u)/sxx; kh=-sxd/(sdd-sxd**2/sxx); ow=(sdd+sxd)/(sdd-sxd**2/sxx); V=sm(X,X); r=se**2/(V+se**2); kl=1/(1+w2-r); B,_=ols_batch(u,[x,Wx]); sl=lambda a:(a@cu)/(cu@cu)
            vs=sm(U,U)-sm(X,U)**2/(V+se**2); vd=sm(U,U)-sm(X,U)**2/(V+se**2*w2/(1+w2)); l1,l2=inv(vs/sv**2),inv(vd/sv**2); b2,_=tsls_batch(u,Wu,[x],[Wx,W@Wx]); r1,bb=qml(u,Wu,[x],lam); r2,bd=qml(u+x,Wu+Wx,[x,Wx],lam); ds=(1-r1)*(1/(1-r1[:,None]*lam)).mean(1); xi=sm(X,U)/(V+se**2)
            o=[md(np.array([np.corrcoef(x[:,j],Wx[:,j])[0,1] for j in range(R)])),md(r),md(ow),md(w2*kl),md(kh),md(kl),sl(B[0]),sl(B[1]),*np.percentile(b2[:,0],[25,50,75]),*np.percentile(r1,[25,50,75]),*np.percentile(l1,[25,50,75]),md(abs(r1-l1)),md(r2),md(l2),md(abs(r2-l2)),md(ds),md(np.interp(l1,gr,sh)),md(abs(bd[0]-1-(1-l2)*w2*kl*xi)),md(abs(bd[1]+l2-(1-l2)*kl*xi))]
            print(f"{name}|{n}|{se}|{sv}|"+"|".join(f"{v:.3f}" for v in o),flush=True)
