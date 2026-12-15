"""Size and power of the feasible tests when both x and u contain strong local noise: Levy-Brownian motion plus i.i.d. noise of standard deviation s, rook lattice.
theta=0.25 in the SLX model (b=0); rho=0.5 with b=1 in the SAR model. usage: mc25_noise_power.py m R Rscpc"""
import sys
from methods import *
m,R,RS=map(int,sys.argv[1:4]); n=m*m; S=grid(m,2)[0]; W=W_lattice(m,2,"rook"); L=cholesky(lbm_cov(S)+1e-11*np.eye(n),lower=True); I=np.eye(n); D=dist(S); np.fill_diagonal(D,0); sc=CSCPC(D)
J={}; Z={}
for s in (.1,.2,.4):
    rng=np.random.default_rng([2525,m,int(10*s)]); dr=lambda:L@rng.normal(size=(n,R))+s*rng.normal(size=(n,R)); u,x=dr(),dr(); Wx=W@x; W2=W@Wx; y1=np.linalg.solve(I-.5*W,x+u); Z[s]=(u,x,Wx); J[s]=(Job(u,[x,Wx]),Job(u,[x,Wx,W2],2),Job(y1,[x,Wx,W2],2))
run(S,[j for v in J.values() for j in v]); cr=stats.t.ppf(.975,n-3); cf=stats.f.ppf(.95,2,n-4)
print("n|noise sd|corr(x,Wx)|corr(u,Wu)|OLS size|FGLS size|power .25|power .1|FGLS-SCPC size|power .25|power .1|FAR size|power|median H|median nu")
for s,(a,b,c) in J.items():
    u,x,Wx=Z[s]; t=lambda d:(a.b[:,1]+d)/a.se[:,1]; o=ols_t(u,[x,Wx]); q=scpc_gls(sc,S,a.par[:RS],u[:,:RS],[x[:,:RS],Wx[:,:RS]],1); co=lambda v:np.median([np.corrcoef(v[:,r],(W@v[:,r]))[0,1] for r in range(200)])
    print(f"{n}|{s}|{co(x):.2f}|{co(u):.2f}|{100*rate(o):.1f}|"+"|".join(f"{100*np.mean(abs(t(d))>cr):.1f}" for d in (0,.25,.1))+"|"+"|".join(f"{100*rate(q,d):.1f}" for d in (0,.25,.1))+f"|{100*np.mean(b.F>cf):.1f}|{100*np.mean(c.F>cf):.1f}|{np.median(a.par[:,2]):.2f}|{np.median(a.par[:,4]):.2f}",flush=True)
