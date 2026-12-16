"""Robustness checks (Appendix S): FGLS and FGLS-SCPC at the variogram selected by REML for the main specification (held fixed),
for alternative regressors (OSM extract of 13 December 2026, official opening dates, industrial polygons of at least 50 ha,
controls for OSM road density), light in the commune interior (500 m inward buffer), distance-band weights of 5, 10 and 20 km,
and the sample without communes at the national border or coast. One process, one thread. Run after vn_c_grid.py."""
from vn_common import *
import json, time
from lib import dist
from vn_d_scpc import CSCPC32
import pickle
_st = pickle.load(open(os.path.join(OUT, "grid_state.pkl"), "rb")); _p = _st["J"]["fgls", "y1", "x1"].par[0]; del _st
law = {"x1": {"par": (float(_p[2]), float(_p[3]), float(_p[4]))}}   # variogram selected by REML on the grid (log light, industrial land)
D2m = D2()
def eig(keep):
    H, tau, nz = law["x1"]["par"]; K = D2m[np.ix_(keep, keep)] + tau ** 2; K **= H; K *= -.5; K -= K.mean(0); K -= K.mean(1, keepdims=True)
    w, V = np.linalg.eigh(K); del K; k0 = np.abs(V.sum(0)).argmax(); w = np.maximum(np.delete(w, k0), 1e-12); V = np.delete(V, k0, 1)
    q = 1 / np.sqrt(w + nz); return lambda v: V @ (q * (V.T @ v))
def scpc(keep):
    Sk = S_km[keep]; S01 = (Sk - Sk.min(0)) / (Sk - Sk.min(0)).max(); Dm = dist(S01); np.fill_diagonal(Dm, 0); s = CSCPC32(Dm); del Dm; return s
def zz(a): return (a - a.mean()) / a.std()
def kap(x, Wm):
    dd = Wm @ x - x; xt = x - x.mean(); Sxx = xt @ xt; Sxd = xt @ dd; Sdd = ((dd - dd.mean()) ** 2).sum(); return -Sxd / (Sdd - Sxd ** 2 / Sxx), Sxd / Sxx
def run(lab, y, x, Wm, f, sc, ctrl=()):
    Xs = [x, Wm @ x] + [c for c in ctrl]; Xm = np.column_stack([np.ones(len(y))] + Xs)
    b = np.linalg.lstsq(Xm, y, rcond=None)[0]; e = y - Xm @ b; s2 = e @ e / (len(y) - Xm.shape[1]); se = np.sqrt(s2 * np.diag(np.linalg.inv(Xm.T @ Xm)))
    Xg = np.column_stack([f(a) for a in Xs]); yg = f(y); G = np.linalg.inv(Xg.T @ Xg); bg = G @ Xg.T @ yg; eg = yg - Xg @ bg; sg = np.sqrt(eg @ eg / (len(y) - Xg.shape[1] - 1) * np.diag(G))
    _, sse, cv = sc(yg, Xg, 1); kh, sr = kap(x, Wm)
    print(f"{lab}| kappa {kh:.2f} Sxd/Sxx {sr:.2f} | SLX own {b[1]:.3f} ({se[1]:.3f}) nb {b[2]:.3f} ({se[2]:.3f}) | FGLS own {bg[0]:.3f} ({sg[0]:.3f}) nb {bg[1]:.3f} ({sg[1]:.3f}) | SCPC se {sse:.3f} cv {cv:.2f} t {bg[1]/sse:.2f}", flush=True)
if __name__ == "__main__":
    t0 = time.time(); allk = np.ones(n, bool); f = eig(allk); sc = scpc(allk); print("setup", round(time.time() - t0), file=sys.stderr, flush=True)
    y1 = Y["y1"][:, 0]; x1 = X["x1"][:, 0]; x2 = X["x2"][:, 0]; ar = d.area_km2.values
    alt = {"x1 OSM 2026-12-13": zz(d.industrial_km2.values / ar), "x2 OSM 2026-12-13": zz((d.motorway_km.values > 0) * 1.),
           "x2 official opening < 2024": zz((d.motorway_open_km_2024.values > 0) * 1.), "x1 polygons >= 50 ha": zz(d.industrial_large_km2_240101.values / ar)}
    print("main x: OSM 2024-01-01; variogram (H,tau,noise)", law["x1"]["par"], "held fixed")
    run("main x1", y1, x1, W, f, sc); run("main x2", y1, x2, W, f, sc)
    for k, v in alt.items(): run(k, y1, v, W, f, sc)
    rd = zz(np.log(d.road_km_all_240101.values / ar + .01)); print("corr(x1, road density)", np.corrcoef(x1, rd)[0, 1].round(3), "corr(x2, rd)", np.corrcoef(x2, rd)[0, 1].round(3))
    run("x1 | road density + W", y1, x1, W, f, sc, (rd, W @ rd)); run("x2 | road density + W", y1, x2, W, f, sc, (rd, W @ rd))
    ri = d.rad2024_int500.values; emp = np.isnan(ri); print("communes without 500 m interior (full-area value used):", emp.sum())
    yi = zz(np.log(np.where(emp, d.rad2024.values, ri) + .5)); print("corr(y1, y1 interior)", np.corrcoef(y1, yi)[0, 1].round(3))
    run("x1 interior light", yi, x1, W, f, sc); run("x2 interior light", yi, x2, W, f, sc)
    yin = yi[~emp]
    from scipy.spatial import cKDTree
    T = cKDTree(S_km)
    for bk in (5, 10, 20):
        P = T.query_pairs(bk, output_type="ndarray"); B = sp.csr_matrix((np.ones(2 * len(P)), (np.r_[P[:, 0], P[:, 1]], np.r_[P[:, 1], P[:, 0]])), shape=(n, n))
        dg = np.asarray(B.sum(1)).ravel(); z0 = dg == 0
        if z0.any():
            _, nn = T.query(S_km[z0], k=2); B = B + sp.csr_matrix((np.ones(z0.sum()), (np.where(z0)[0], nn[:, 1])), shape=(n, n)); dg = np.asarray(B.sum(1)).ravel()
        Wb = sp.diags(1 / dg) @ B; print(f"band {bk} km: mean neighbors {dg.mean():.1f}, without neighbor in band {z0.sum()}")
        run(f"x1 band {bk} km", y1, x1, Wb, f, sc); run(f"x2 band {bk} km", y1, x2, Wb, f, sc)
    ed = d.edge500.values == 1; kp = ~ed; print("edge communes (within 500 m of national border or coast):", ed.sum(), "share", ed.mean().round(3))
    A2 = A[kp][:, kp].tocsr(); dg = np.asarray(A2.sum(1)).ravel(); kp2 = kp.copy(); kp2[np.where(kp)[0][dg == 0]] = False
    A2 = A[kp2][:, kp2].tocsr(); W2 = sp.diags(1 / np.asarray(A2.sum(1)).ravel()) @ A2; f2 = eig(kp2); sc2 = scpc(kp2); print("kept", kp2.sum())
    run("x1 no edge communes", zz(y1[kp2]), zz(x1[kp2]), W2, f2, sc2); run("x2 no edge communes", zz(y1[kp2]), zz(x2[kp2]), W2, f2, sc2)
    print("done", round(time.time() - t0), file=sys.stderr, flush=True)
