"""Size and power at 5%: SLX test of theta and SAR test of rho. Conventional, LBM-GLS and feasible GLS (fgls.py). x has the law of u.
usage: mc11_feasible.py rook|6nn m R"""
import sys
from fgls import *
from mc8_fields import fbm
from mc9_size_fn import gls
from scipy import stats
def laws(S,m):
    n=len(S); ch=lambda K:cholesky(K+1e-11*np.eye(n),lower=True); D=dist(S); np.fill_diagonal(D,0); off=np.array([(a,b) for a in (-1,0,1) for b in (-1,0,1)])/m; P=(S[:,None]+off[None]).reshape(-1,2)+2
    r=np.sqrt((P**2).sum(1)).reshape(n,9).mean(1); K9=sum(np.sqrt(((S[:,None]+off[i]-S[None]-off[j])**2).sum(-1)) for i in range(9) for j in range(9))/81
    return {"LBM":ch(lbm_cov(S)),"LTU":ch(np.exp(-20*D)/40),"noise":None,"avg":ch(.5*(r[:,None]+r[None]-K9)),"H75":ch(fbm(S,.75)),"aniso":ch(lbm_cov(S@np.diag([3.,1.])))}
if __name__=="__main__":
    site,m,R=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); rng=np.random.default_rng([4242,m,len(site)]); n=m*m; S=grid(m,2)[0] if site=="rook" else rng.uniform(size=(n,2)); W=W_lattice(m,2,"rook") if site=="rook" else W_knn(S,6); F=laws(S,m); Li=solve_triangular(F["LBM"],np.eye(n),lower=True); J={}; res={}
    cr=stats.t.ppf(.975,n-3); cf=stats.f.ppf(.95,2,n-4); I=np.eye(n)
    for nm,f in F.items():
        dr=lambda:(F["LBM"]@rng.normal(size=(n,R))+.1*rng.normal(size=(n,R))) if f is None else f@rng.normal(size=(n,R))
        u,x=dr(),dr(); Wx=W@x; W2=W@Wx; y1=np.linalg.solve(I-.5*W,x+u); o=[]
        t=ols_batch(u,[x,Wx])[1][1]; o+=[np.mean(abs(t)>cr)]; tg,_=gls(u,[x,Wx],Li); o+=[np.mean(abs(tg[1])>cr)]
        b,V=tsls_batch(u,W@u,[x],[Wx,W2]); o+=[np.mean(abs(b[:,0]/np.sqrt(V[:,0,0]))>1.96)]; _,r1=gls(u,[x,Wx,W2],Li); _,r2=gls(u,[x],Li); o+=[np.mean((r2-r1)/2/(r1/(n-4))>cf)]
        tp,_=gls(u+.25*Wx,[x,Wx],Li); _,r1=gls(y1,[x,Wx,W2],Li); _,r2=gls(y1,[x],Li); o+=[np.mean(abs(tp[1])>cr),np.mean((r2-r1)/2/(r1/(n-4))>cf)]; res[nm]=o
        J[nm]=(Job(u,[x,Wx]),Job(u,[x,Wx,W2],2),Job(y1,[x,Wx,W2],2))
    run(S,[j for v in J.values() for j in v])
    print("site|n|law|OLS|GLS|FGLS|2SLS|AR|FAR|power GLS|power FGLS|power AR|power FAR|median H|tau|stretch|noise")
    for nm,(a,b,c) in J.items():
        o=res[nm]; t=a.b[:,1]/a.se[:,1]; tp=(a.b[:,1]+.25)/a.se[:,1]; v=[o[0],o[1],np.mean(abs(t)>cr),o[2],o[3],np.mean(b.F>cf),o[4],np.mean(abs(tp)>cr),o[5],np.mean(c.F>cf),*np.median(a.par[:,[2,3,0,4]],0)]
        print(f"{site}|{n}|{nm}|"+"|".join(f"{z:.3f}" for z in v),flush=True)
