"""Classical measurement error under GLS. x=X+e is observed, y=bX+theta WX+u, X and u Levy-Brownian with equal scale, e i.i.d. with variance nu*h (units of Example 3).
Spectral limits of the GLS coefficients of (x,Wx), and medians over R samples on the lattice."""
from lib import *
def spec(name,nu,N=400):
    g=(np.arange(N)+.5)/N*2*np.pi-np.pi; a,b=np.meshgrid(g,g); J=range(-12,13); f=sum(((a+2*np.pi*i)**2+(b+2*np.pi*j)**2)**-1.5 for i in J for j in J)+1.12/(2*np.pi*12.5*2*np.pi)
    fX=f/np.mean(2*(1-np.cos(a))*f); P=stencil(name); w=sum(np.cos(p[0]*a+p[1]*b) for p in P)/len(P); r=(fX+nu)/fX; M=np.array([[r.mean(),(w*r).mean()],[(w*r).mean(),(w*w*r).mean()]]); return np.linalg.solve(M,np.array([[1,w.mean()],[w.mean(),(w*w).mean()]]))
m,R=32,1000; n=m*m; S,_=grid(m,2); L=cholesky(lbm_cov(S+.5),lower=True); Li=solve_triangular(L,np.eye(n),lower=True); o=Li@np.ones(n); p=lambda A:A-np.outer(o,o@A)/(o@o); rng=np.random.default_rng(2626)
print("W|nu|true (b,theta)|limit b|limit theta|median b|median theta")
for nm in("rook","queen"):
    W=W_lattice(m,2,nm)
    for nu in(.1,.5,1.,4.):
        T=spec(nm,nu); X=L@rng.normal(size=(n,R)); u=L@rng.normal(size=(n,R)); x=X+np.sqrt(nu/m)*rng.normal(size=(n,R)); z1,z2=p(Li@x),p(Li@(W@x)); A=np.array([[(z1*z1).sum(0),(z1*z2).sum(0)],[(z1*z2).sum(0),(z2*z2).sum(0)]]).transpose(2,0,1)
        for j,(b,t) in enumerate(((1,0),(0,1))):
            Y=p(Li@(b*X+t*(W@X)+u)); B=np.linalg.solve(A,np.array([(z1*Y).sum(0),(z2*Y).sum(0)]).T[...,None])[...,0]; print(f"{nm}|{nu}|({b},{t})|{T[0,j]:.3f}|{T[1,j]:.3f}|{np.median(B[:,0]):.3f}|{np.median(B[:,1]):.3f}",flush=True)
