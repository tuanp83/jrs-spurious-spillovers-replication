"""Number of dispersed eigenvalues of V_{eta'}^{-1}V_eta with noise of fixed variance (case (ii) of the proposition on estimation with the error covariance, lemma 'Two scales').
Variogram |Y k|^{2H}/2 + r m^{2H} in lattice steps, i.e. |Y s|^{2H}/2 + r in units of the region. N = min over c of #{chi_j outside [c(1-eps),c(1+eps)]}, contrasts that sum to zero (q=1).
exact: generalized eigenvalues on the m x m lattice. symbol: the ratio of the spectral densities at the frequencies 2 pi j/m, for larger m.
bound: prod_j cosh(ln(chi_j/geometric mean)/2)^{-1/2}, the bound on the probability that the wrong variogram has the larger restricted likelihood (lemma 'Dispersed eigenvalues', K=0).
usage: mc33_dispersed.py exact m1,m2,... | symbol m1,m2,... | bound | report"""
import sys,numpy as np
from scipy.linalg import eigh
from scipy.special import gamma
EPS=(.1,.2)
PAIRS=[((H,r,1.),(H,2*r,1.)) for H in (.25,.5,.75) for r in (.04,.25)]+[((.5,r,1.),(.5,r,2.)) for r in (.04,.25)]+[((.5,r,1.),(H,r,1.)) for H in (.35,.65) for r in (.04,.25)]
def V(m,H,r,l):
    """U'KU for U orthonormal and orthogonal to 1, by a Householder reflection that maps 1 to a multiple of the first unit vector"""
    n=m*m; k=np.arange(m); d=k[:,None]-k[None]; D=np.sqrt(l*d[:,None,:,None]**2+d[None,:,None,:]**2/l).reshape(n,n); K=-.5*D**(2*H); del D
    K[np.diag_indices(n)]+=r*m**(2*H); v=np.ones(n); v[0]+=n**.5; v/=np.linalg.norm(v); p=K@v; K-=2*np.outer(v,p)+2*np.outer(p,v)-4*(v@p)*np.outer(v,v); return K[1:,1:]
def count(chi,e):
    s=np.sort(chi); return len(s)-(np.searchsorted(s,s*(1+e)/(1-e),side="right")-np.arange(len(s))).max()
def lbound(chi): u=np.log(chi); u=(u-u.mean())/2; return -.5*np.log(np.cosh(u)).sum()/np.log(10)
def spec(m,H,r,l):
    """folded density of |Yk|^{2H}/2 plus the density of the noise at 2 pi j/m, j != 0; the sum over |l|>T is replaced by an integral"""
    c=.5*4**H*gamma(1+H)*H/(np.pi*gamma(1-H)); w=2*np.pi*(np.arange(m)-(m-1)//2)/m; a,b=np.meshgrid(w,w,indexing="ij"); T=12; f=np.zeros((m,m))
    with np.errstate(divide="ignore"):
        for i in range(-T,T+1):
            for j in range(-T,T+1): f+=((a+2*np.pi*i)**2/l+(b+2*np.pi*j)**2*l)**(-1-H)
    t=(np.arange(-200,200)+.5)*np.pi/200/2; R=2*np.pi*(T+.5); th=np.linspace(0,2*np.pi,4001)[:-1]; rad=R/np.maximum(abs(np.cos(th)),abs(np.sin(th))); tail=(rad**(-2*H)/(2*H)*(np.cos(th)**2/l+np.sin(th)**2*l)**(-1-H)).mean()*2*np.pi/(2*np.pi)**2
    f=c*(f+tail)+r*m**(2*H)/(2*np.pi)**2; return f[np.isfinite(f)]
if __name__=="__main__":
    md=sys.argv[1]; O="../results/mc33_%s.txt"
    if md=="bound":
        with open(O%"bound64","w") as o:
            print("H|r|lambda|H'|r'|lambda'|m|log10 bound|bound|count",file=o)
            for a,b in PAIRS:
                chi=eigh(V(64,*a),V(64,*b),eigvals_only=True,overwrite_a=True,overwrite_b=True); l=float(lbound(chi)); print("|".join(map(str,(*a,*b,64,f"{l:.5f}",f"{10**l:.4f}",count(chi,.1)))),file=o,flush=True)
    elif md!="report":
        with open(O%md,"a") as o:
            for m in map(int,sys.argv[2].split(",")):
                for a,b in PAIRS:
                    chi=eigh(V(m,*a),V(m,*b),eigvals_only=True,overwrite_a=True,overwrite_b=True) if md=="exact" else spec(m,*a)/spec(m,*b)
                    print("|".join(map(str,(*a,*b,m,*(count(chi,e) for e in EPS),round(float(lbound(chi)),2)))),file=o,flush=True)
    else:
        for md in ("exact","symbol"):
            r=[list(map(float,l.split("|"))) for l in open(O%md)]; print(f"\n{md}: counts for eps={EPS[0]} at each m; slopes of ln N on ln m over all m and over the two largest, eps={EPS}; 2/(1+min H); log10 of the bound")
            for a,b in PAIRS:
                z=np.array(sorted(x[6:] for x in r if tuple(x[:6])==a+b)); 
                if len(z)<2: continue
                s=lambda q,c:np.polyfit(np.log(q[:,0]),np.log(q[:,c]),1)[0]; print(a,"|",b,"|",dict(zip(z[:,0].astype(int),z[:,1].astype(int))),"|","all",*(f"{s(z,c):.2f}" for c in (1,2)),"| last",*(f"{s(z[-2:],c):.2f}" for c in (1,2)),"|",f"{2/(1+min(a[0],b[0])):.2f}","|",z[:,3])
