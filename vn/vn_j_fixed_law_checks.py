"""Checks with the variogram held at the REML estimate of the main specification: (1) invariance under an injected theta
(REML over two grid cells for three placebo draws); (2) OLS-SCPC for the data and the placebo draws; (3) share of a smooth
common component correlated with x that enters the neighbor coefficient (Table S, smooth confounders); (4) heterogeneous or
nonlinear own effects without spillover; (5) interchange-based exposure; (6) transformation of the outcome; (7) change in
light 2014-2024 on the change in expressway exposure. One process. Run after vn_c_grid.py."""
from vn_common import *
import pickle, time
from lib import dist, ols_batch
from vn_d_scpc import CSCPC32
from fgls import Job, NG
from scipy import stats
t0 = time.time(); st = pickle.load(open(os.path.join(OUT, "grid_state.pkl"), "rb")); J = st["J"]; p0 = J["fgls", "y1", "x1"].par[0]; p2 = J["fgls", "y2", "x1"].par[0]
U = {(xk, lw): J["P", xk, lw, "u"][:, :500].copy() for xk in X for lw in ("EST", "LBM")}; PJ = {(xk, lw): (J["P", xk, lw, "fgls"].b[:500].copy(), J["P", xk, lw, "fgls"].par[:500].copy()) for xk in X for lw in ("EST",)}; del st, J
D2m = D2()
def eigc(H, tau):
    K = D2m + tau ** 2; K **= H; K *= -.5; K -= K.mean(0); K -= K.mean(1, keepdims=True); w, V = np.linalg.eigh(K); del K
    k0 = np.abs(V.sum(0)).argmax(); return np.maximum(np.delete(w, k0), 1e-12), np.delete(V, k0, 1)
w0, V0 = eigc(p0[2], p0[3]); nz0 = p0[4]; q0 = 1 / np.sqrt(w0 + nz0); f = lambda v: V0 @ (q0[:, None] * (V0.T @ v)) if v.ndim > 1 else V0 @ (q0 * (V0.T @ v))
print("law y1 (H,tau,noise)", p0[2:], "law y2", p2[2:], "eig", round(time.time() - t0), flush=True)
# (1) invariance: REML over two cells for three placebo draws, with and without an injected 0.05*Wx
x = X["x2"]; Wx = W @ x; u = U["x2", "EST"][:, :3]; R3 = 3
for th in (0., .05):
    jb = Job(u + th * Wx, [np.repeat(x, R3, 1), np.repeat(Wx, R3, 1)])
    jb.step((1., 0., p0[2], p0[3]), w0, V0)
    if th == 0: wL, VL = eigc(.5, 0.)
    jb.step((1., 0., .5, 0.), wL, VL); print(f"invariance theta {th}: b_Wx {jb.b[:,1].round(4)} se {jb.se[:,1].round(4)} par {jb.par[:,2:].round(3).tolist()}", flush=True)
del wL, VL
S01 = (S_km - S_km.min(0)) / (S_km - S_km.min(0)).max(); Dm = dist(S01); np.fill_diagonal(Dm, 0); sc = CSCPC32(Dm); del Dm; print("scpc", round(time.time() - t0), flush=True)
def zz(a): return (a - a.mean()) / a.std()
def kap(x, Wm=W):
    dd = Wm @ x - x; xt = x - x.mean(); Sxx = xt @ xt; Sxd = xt @ dd; Sdd = ((dd - dd.mean()) ** 2).sum(); return -Sxd / (Sdd - Sxd ** 2 / Sxx)
def reg(y, x, ff=f, scpc=True):
    """SLX OLS va FGLS (variogram co dinh) cua y theo (1,x,Wx); tra ve (b_own,b_nb) OLS, FGLS, va SCPC (se, cv) cho Wx"""
    Xm = np.column_stack([np.ones(n), x, W @ x]); b = np.linalg.lstsq(Xm, y, rcond=None)[0]
    Xg = np.column_stack([ff(x), ff(W @ x)]); yg = ff(y); bg = np.linalg.lstsq(Xg, yg, rcond=None)[0]
    eg = yg - Xg @ bg; sg = np.sqrt(eg @ eg / (n - 3) * np.diag(np.linalg.inv(Xg.T @ Xg)))
    s = sc(yg, Xg, 1)[1:] if scpc else (np.nan, np.nan); return b[1:], bg, sg, s
y1 = Y["y1"][:, 0]; sdy = np.log(d.rad2024.values + .5).std()
# (2) OLS-SCPC
class Fixed:
    def __init__(s, x):
        s.Xm = np.column_stack([np.ones(n), x, W @ x]); _, _, s.cv = sc(y1, s.Xm, 2); s.XX = np.linalg.inv(s.Xm.T @ s.Xm)
    def __call__(s, y):
        b = s.XX @ s.Xm.T @ y; e = y - s.Xm @ b; g = n * (s.Xm * e[:, None]) @ s.XX[:, 2]; g = g - g.mean(); return b[2], np.sqrt(((sc.r.T @ g) ** 2).sum() / sc.q) / np.sqrt(n)
for xk in X:
    F_ = Fixed(X[xk][:, 0]); b, se = F_(y1); print(f"OLS-SCPC data {xk}: theta {b:.3f} se {se:.3f} cv {F_.cv:.2f} t {b/se:.2f} reject {abs(b/se) > F_.cv}", flush=True)
    for lw in ("EST", "LBM"):
        v = np.array([F_(U[xk, lw][:, r]) for r in range(500)]); print(f"   placebo {lw}: OLS-SCPC rejection {np.mean(np.abs(v[:,0]/v[:,1]) > F_.cv):.3f}", flush=True)
# (3) smooth common component: x averaged with a Gaussian kernel of bandwidth b km, standardized
print("\n(3) smooth confounder c: share of c in neighbor coefficient = coefficient of Wx in regression of c on (1,x,Wx)")
G = D2m.copy(); G *= -(H_KM ** 2); 
for bw in (5, 10, 20, 30):
    K = np.exp(G / (2 * bw ** 2)); K /= K.sum(1, keepdims=True)
    for xk in X:
        x = X[xk][:, 0]; c = zz(K @ x); bo, bg, sg, _ = reg(c, x, scpc=False)
        print(f"   bw {bw} km {xk}: corr(c,x) {np.corrcoef(c,x)[0,1]:.2f} | OLS own {bo[0]:.3f} nb {bo[1]:.3f} | FGLS own {bg[0]:.3f} nb {bg[1]:.3f} (se {sg[1]:.3f}) | ratio nb FGLS/OLS {bg[1]/bo[1]:.3f}", flush=True)
    del K
rd = zz(np.log(d.road_km_all_240101.values / d.area_km2.values + .01))
for bw in (0, 10, 30):
    if bw: K = np.exp(G / (2 * bw ** 2)); K /= K.sum(1, keepdims=True); c = zz(K @ rd); del K
    else: c = rd
    for xk in X:
        x = X[xk][:, 0]; bo, bg, sg, _ = reg(c, x, scpc=False); print(f"   road density smoothed {bw} km, {xk}: corr {np.corrcoef(c,x)[0,1]:.2f} | OLS nb {bo[1]:.3f} | FGLS nb {bg[1]:.3f} (se {sg[1]:.3f}) | ratio {bg[1]/bo[1]:.3f}", flush=True)
del G
# (4) heterogeneous or nonlinear own effects, theta = 0
print("\n(4) heterogeneous or nonlinear own effects without spillover: coefficient of Wx when y = signal (per unit of signal sd)")
x1r = d.industrial_km2_240101.values / d.area_km2.values; x1 = X["x1"][:, 0]; x2 = X["x2"][:, 0]; jn = (d.junction_n_240101.values > 0) * 1.
sig = {"x2: effect only in communes with a junction": (jn, x2), "x1: threshold, effect if share > 10%": (zz((x1r > .1) * 1.), x1),
       "x1: concave, sqrt(share)": (zz(np.sqrt(x1r)), x1), "x1: effect scaled by road density, x*(1+0.5 rd)": (zz(x1 * (1 + .5 * rd)), x1), "x2: effect scaled by road density": (zz(x2 * (1 + .5 * rd)), x2)}
for k, (s, x) in sig.items():
    bo, bg, sg, (sse, cv) = reg(zz(s), x); print(f"   {k}: OLS own {bo[0]:.3f} nb {bo[1]:.3f} | FGLS own {bg[0]:.3f} nb {bg[1]:.3f} SCPC se {sse:.3f}", flush=True)
s = zz(W @ jn); bo, bg, sg, _ = reg(s, x2, scpc=False); print(f"   x2: true spillover through junction neighbors W*junction: OLS nb {bo[1]:.3f} FGLS nb {bg[1]:.3f} (recovered share of a unit spillover in sd of W*junction)", flush=True)
# (5) interchanges, (6) outcome transformation, (7) change in exposure
def row(lab, y, x):
    bo, bg, sg, (sse, cv) = reg(y, x); kh = kap(x); print(f"   {lab}| kappa {kh:.2f} | SLX nb {bo[1]:.3f} | FGLS own {bg[0]:.3f} nb {bg[1]:.3f} | SCPC se {sse:.3f} cv {cv:.2f} t {bg[1]/sse:.2f} CI [{bg[1]-cv*sse:.3f}, {bg[1]+cv*sse:.3f}]", flush=True)
print("\n(5) interchanges (OSM 2024-01-01 motorway_junction)")
row("junction in commune", y1, zz(jn)); row("junction within 5 km", y1, zz((d.junction_dist_km_240101.values <= 5) * 1.)); row("log distance to junction (neg)", y1, zz(-np.log(d.junction_dist_km_240101.values + 1)))
op = (d.motorway_open_km_2024.values > 0) * 1.; row("crossed, official opening < 2024", y1, zz(op)); print("   sd raw verified", op.std().round(4), "share", op.mean().round(4))
print("\n(6) outcome transformation"); r24 = d.rad2024.values
for lab, yy in (("log(rad+0.1)", np.log(r24 + .1)), ("log(rad+1)", np.log(r24 + 1)), ("asinh(rad)", np.arcsinh(r24))):
    for xk in X: row(f"{lab} {xk}", zz(yy), X[xk][:, 0])
print("\n(7) change in light 2014-2024 on change in exposure, variogram of y2"); del V0
w2, V2 = eigc(p2[2], p2[3]); q2 = 1 / np.sqrt(w2 + p2[4]); f2 = lambda v: V2 @ (q2 * (V2.T @ v)); y2 = Y["y2"][:, 0]
new = ((d.motorway_open_km_2024.values > 0) & (d.motorway_open_km_2014.values == 0)) * 1.; print("   newly crossed 2014-2023:", int(new.sum()), "crossed before 2014:", int((d.motorway_open_km_2014.values > 0).sum()))
for lab, x in (("newly crossed", zz(new)), ("crossed 2024 (main)", x2)):
    bo, bg, sg, (sse, cv) = reg(y2, x, ff=f2); print(f"   {lab}| SLX nb {bo[1]:.3f} | FGLS own {bg[0]:.3f} nb {bg[1]:.3f} | SCPC se {sse:.3f} cv {cv:.2f} t {bg[1]/sse:.2f}", flush=True)
print("done", round(time.time() - t0), flush=True)
