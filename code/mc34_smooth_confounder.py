"""SLX test of theta=0 when (i) x and u share a common component F that is smoother than x
(F fractional with H=0.75, or LBM averaged over 5x5 sites), and (ii) the own effect is heterogeneous or nonlinear, theta=0 throughout.
Rook lattice m x m, x and u otherwise LBM. Procedures: OLS, GLS (LBM), FGLS (REML grid of fgls.py), FGLS-SCPC.
usage: mc34_smooth_confounder.py m R"""
import sys,time
from methods import *
from mc8_fields import fbm
from mc9_size_fn import gls
from scipy import stats
m,R=int(sys.argv[1]),int(sys.argv[2]); n=m*m; S,Jg=grid(m,2); W=W_lattice(m,2,"rook"); rng=np.random.default_rng([3434,m]); cr=stats.t.ppf(.975,n-3); t0=time.time()
ch=lambda K:cholesky(K+1e-11*np.eye(n),lower=True); L=ch(lbm_cov(S)); L75=ch(fbm(S,.75)); Li=solve_triangular(L,np.eye(n),lower=True)
A5=np.zeros((n,n))
for a in range(-2,3):
    for b in range(-2,3):
        T=Jg+np.array((a,b)); ok=((T>=0)&(T<m)).all(1); A5[np.where(ok)[0],T[ok]@np.array([m,1])]=1
A5/=A5.sum(1,keepdims=True)
g=lambda Lm:Lm@rng.normal(size=(n,R)); sd=lambda v:v/v.std(0)
L1,L2,L3,L4=g(L),g(L),g(L),g(L); F75=g(L75); Z75=g(L75); FA=A5@L3
D={}
D["conf: F smoother (H=0.75)"]=(L1+F75,L2+F75,0)
D["conf: F = 5x5 average of LBM"]=(L1+FA,L2+FA,0)
D["conf: F rough, same law as x (Table conf)"]=(L1+L4,L2+L4,0)
xb=L1; zs=sd(Z75-Z75.mean(0)); D["heterogeneous b(s)=1+0.5 z(s), z smooth"]=(xb,L2,(1+.5*zs)*xb)
D["nonlinear: max(x-median,0)"]=(xb,L2,sd(np.maximum(xb-np.median(xb,0),0)))
D["binary threshold: 1(x>q90)"]=(xb,L2,sd((xb>np.quantile(xb,.9,0))*1.))
jobs={};Y={}
for k,(x,u,s) in D.items():
    y=u+(s if not isinstance(s,int) else 0); Wx=W@x; Y[k]=(y,x,Wx); jobs[k]=Job(y,[x,Wx])
run(S,list(jobs.values())); print("reml",round(time.time()-t0),file=sys.stderr,flush=True)
Dm=dist(S); np.fill_diagonal(Dm,0); sc=CSCPC(Dm)
print("design|n|mean theta OLS|mean theta GLS|mean theta FGLS|rej OLS|rej GLS(LBM)|rej FGLS|rej FGLS-SCPC|corr(F,x) or note")
for k,(y,x,Wx) in Y.items():
    B,t=ols_batch(y,[x,Wx]); tg,_=gls(y,[x,Wx],Li)
    o=Li@np.ones((n,1)); P=lambda A_:A_-o@(o.T@A_)/(o.T@o)
    bg=[]; 
    for r in range(R):
        Xg=np.column_stack([P(Li@x[:,[r]]),P(Li@Wx[:,[r]])]); bg.append(np.linalg.lstsq(Xg,P(Li@y[:,[r]])[:,0],rcond=None)[0][1])
    j=jobs[k]; fs=scpc_gls(sc,S,j.par,y,[x,Wx],1)
    print(f"{k}|{n}|{B[1].mean():.3f}|{np.mean(bg):.3f}|{j.b[:,1].mean():.3f}|{np.mean(abs(t[1])>cr):.3f}|{np.mean(abs(tg[1])>cr):.3f}|{np.mean(abs(j.b[:,1]/j.se[:,1])>cr):.3f}|{rate(fs):.3f}|",flush=True)
print("done",round(time.time()-t0),file=sys.stderr,flush=True)
