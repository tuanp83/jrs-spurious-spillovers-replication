"""kappa_W = m1/(2 m1 - D), m1 = sum w_k|k|, D = sum w_k w_l |k-l| for symmetric stencils;
plus smallest eigenvalue of the 2SLS instrument matrix Q (d, d2) and of the differenced-SLX matrix."""
import numpy as np, itertools
def st(pts, f=lambda r: 1.0):
    P=np.array(pts,float); w=np.array([f(np.linalg.norm(p)) for p in P]); return P,w/w.sum()
def box(d,R,rule):
    return [p for p in itertools.product(range(-R,R+1),repeat=d) if any(p) and rule(np.array(p))]
S={
 "d=1 {+-1}":st([(-1,),(1,)]),
 "d=1 k=2 uniform":st(box(1,2,lambda p:True)),
 "d=1 k=5 uniform":st(box(1,5,lambda p:True)),
 "d=1 k=2 inverse distance":st(box(1,2,lambda p:True),lambda r:1/r),
 "d=2 rook":st(box(2,1,lambda p:abs(p).sum()==1)),
 "d=2 queen":st(box(2,1,lambda p:True)),
 "d=2 queen inverse distance":st(box(2,1,lambda p:True),lambda r:1/r),
 "d=2 radius 2":st(box(2,2,lambda p:(p**2).sum()<=4)),
 "d=2 radius 3":st(box(2,3,lambda p:(p**2).sum()<=9)),
 "d=2 radius 5":st(box(2,5,lambda p:(p**2).sum()<=25)),
 "d=3 six-neighbour":st(box(3,1,lambda p:abs(p).sum()==1)),
 "d=3 26-neighbour":st(box(3,1,lambda p:True)),
}
def N(P,Q): return np.linalg.norm(P[:,None]-Q[None],axis=-1)
for nm,(P,w) in S.items():
    m1=w@np.linalg.norm(P,axis=1); D=w@N(P,P)@w; k=m1/(2*m1-D)
    # stencil of W^2 (includes zero)
    P2=(P[:,None]+P[None]).reshape(-1,P.shape[1]); w2=np.outer(w,w).ravel()
    r=np.linalg.norm; z=np.zeros((1,P.shape[1]))
    c=lambda A,a,B,b: .5*(a@r(A,axis=1)+b@r(B,axis=1)-a@N(A,B)@b)
    Q=np.array([[c(P,w,P,w),c(P,w,P2,w2)],[c(P,w,P2,w2),c(P2,w2,P2,w2)]])
    print(f"{nm:28s} m1={m1:.4f} D={D:.4f} kappa={k:.4f} omega=(2m1-D)/2={m1-D/2:.4f} eigmin(Q)={np.linalg.eigvalsh(Q)[0]:.4f}")
