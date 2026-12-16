"""Interchange-based exposure (OpenStreetMap motorway_junction, 1 January 2024): placebo regressions on the map
(500 draws of the estimated law, variogram held fixed), variants (road density, interior light, verified expressways as
controls, Levy-Brownian error, without edge communes) and the empirical p-value of OLS-SCPC. One process."""
from vn_common import *
import pickle, time
from lib import dist, ols_batch
from vn_d_scpc import CSCPC32
t0 = time.time(); st = pickle.load(open(os.path.join(OUT, "grid_state.pkl"), "rb")); J = st["J"]; p0 = J["fgls", "y1", "x1"].par[0]
U = J["P", "x2", "EST", "u"][:, :500].copy(); del st, J
D2m = D2()
def eigc(H, tau, keep=None):
    Dk = D2m if keep is None else D2m[np.ix_(keep, keep)]
    K = Dk + tau ** 2; K **= H; K *= -.5; K -= K.mean(0); K -= K.mean(1, keepdims=True); w, V = np.linalg.eigh(K); del K
    k0 = np.abs(V.sum(0)).argmax(); return np.maximum(np.delete(w, k0), 1e-12), np.delete(V, k0, 1)
def mkf(w, V, nz): q = 1 / np.sqrt(w + nz); return lambda v: V @ (q[:, None] * (V.T @ v)) if v.ndim > 1 else V @ (q * (V.T @ v))
w0, V0 = eigc(p0[2], p0[3]); f0 = mkf(w0, V0, p0[4])
def mksc(keep=None):
    Sk = S_km if keep is None else S_km[keep]; S01 = (Sk - Sk.min(0)) / (Sk - Sk.min(0)).max(); Dm = dist(S01); np.fill_diagonal(Dm, 0); s = CSCPC32(Dm); del Dm; return s
sc = mksc(); print("setup", round(time.time() - t0), flush=True)
zz = lambda a: (a - a.mean()) / a.std(); y1 = Y["y1"][:, 0]; ar = d.area_km2.values; dj = d.junction_dist_km_240101.values
def kap(x, Wm):
    dd = Wm @ x - x; xt = x - x.mean(); Sxx = xt @ xt; Sxd = xt @ dd; Sdd = ((dd - dd.mean()) ** 2).sum(); return -Sxd / (Sdd - Sxd ** 2 / Sxx)
def fit(y, x, f, s, Wm=W, ctrl=()):
    Xs = [x, Wm @ x] + list(ctrl); Xm = np.column_stack([np.ones(len(y))] + Xs); b = np.linalg.lstsq(Xm, y, rcond=None)[0]
    Xg = np.column_stack([f(a) for a in Xs]); yg = f(y); bg = np.linalg.lstsq(Xg, yg, rcond=None)[0]; _, se, cv = s(yg, Xg, 1); return b[1:3], bg[:2], se, cv
def row(lab, y, x, f=f0, s=None, Wm=W, ctrl=()):
    s = s or sc; b, bg, se, cv = fit(y, x, f, s, Wm, ctrl); print(f"{lab}| kappa {kap(x, Wm):.2f} | SLX own {b[0]:.3f} nb {b[1]:.3f} | FGLS own {bg[0]:.3f} nb {bg[1]:.3f} | SCPC se {se:.3f} cv {cv:.2f} t {bg[1]/se:.2f} CI [{bg[1]-cv*se:.3f}, {bg[1]+cv*se:.3f}]", flush=True); return b, bg, se, cv
REG = {"junction within 5 km": zz((dj <= 5) * 1.), "junction within 3 km": zz((dj <= 3) * 1.), "junction within 10 km": zz((dj <= 10) * 1.), "junction in commune": zz((d.junction_n_240101.values > 0) * 1.),
       "x1 industrial (main)": X["x1"][:, 0], "x2 crossed (main)": X["x2"][:, 0]}
print("share of communes: within 3/5/10 km", [(dj <= k).mean().round(3) for k in (3, 5, 10)], "sd raw 5 km", ((dj <= 5) * 1.).std().round(4))
for k, x in REG.items():
    b, bg, se, cv = row(k, y1, x)
    # placebo: u from the estimated law, x fixed
    Wx = W @ x; Xm = np.column_stack([np.ones(n), x, Wx]); XX = np.linalg.inv(Xm.T @ Xm); Bo = XX @ Xm.T @ U; e = U - Xm @ Bo
    Xg = np.column_stack([f0(x), f0(Wx)]); G = np.linalg.inv(Xg.T @ Xg); Ug = f0(U); Bg = G @ Xg.T @ Ug
    _, _, cvg = sc(Ug[:, 0], Xg, 1); rej = []
    for r in range(500): _, s_, c_ = sc(Ug[:, r], Xg, 1); rej.append(abs(Bg[1, r]) / s_ > c_)
    # OLS-SCPC: the critical value depends only on the regressors
    _, _, cvo = sc(y1, Xm, 2)
    def ose(res): g = n * (Xm * res[:, None]) @ XX[:, 2]; g = g - g.mean(); return np.sqrt(((sc.r.T @ g) ** 2).sum() / sc.q) / np.sqrt(n)
    bo = (XX @ Xm.T @ y1)[2]; to = bo / ose(y1 - Xm @ (XX @ Xm.T @ y1)); tp = np.array([Bo[2, r] / ose(e[:, r]) for r in range(500)])
    print(f"   placebo EST (R=500): FGLS-SCPC rejection {np.mean(rej):.3f} | share |SLX|>=obs {np.mean(np.abs(Bo[2]) >= abs(b[1])):.3f} | share |FGLS|>=obs {np.mean(np.abs(Bg[1]) >= abs(bg[1])):.3f}"
          f" | OLS-SCPC data t {to:.2f} cv {cvo:.2f}, placebo rejection {np.mean(np.abs(tp) > cvo):.3f}, empirical p {np.mean(np.abs(tp) >= abs(to)):.3f}", flush=True)
x = REG["junction within 5 km"]
rd = zz(np.log(d.road_km_all_240101.values / ar + .01)); row("J5 | road density + W", y1, x, ctrl=(rd, W @ rd))
ri = d.rad2024_int500.values; emp = np.isnan(ri); yi = zz(np.log(np.where(emp, d.rad2024.values, ri) + .5)); row("J5 interior light", yi, x)
op = (d.motorway_open_km_2024.values > 0) * 1.; row("J5 with crossed (verified) and its lag as controls", y1, x, ctrl=(zz(op), W @ zz(op)))
wL, VL = eigc(.5, 0.); fL = mkf(wL, VL, 0.); del VL
for k in ("junction within 5 km", "x1 industrial (main)", "x2 crossed (main)"): row(f"{k} | LBM error", y1, REG[k], f=fL)
del fL, wL
ed = d.edge500.values == 1; kp = ~ed; A2 = A[kp][:, kp].tocsr(); dg = np.asarray(A2.sum(1)).ravel(); kp2 = kp.copy(); kp2[np.where(kp)[0][dg == 0]] = False
A2 = A[kp2][:, kp2].tocsr(); W2 = sp.diags(1 / np.asarray(A2.sum(1)).ravel()) @ A2; del V0; w2, V2 = eigc(p0[2], p0[3], kp2); f2 = mkf(w2, V2, p0[4]); del sc; sc2 = mksc(kp2)
row("J5 without edge communes", zz(y1[kp2]), zz(x[kp2]), f=f2, s=sc2, Wm=W2)
print("done", round(time.time() - t0), flush=True)
