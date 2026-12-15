"""Conventional estimates (OLS, SLX, 2SLS, SAR/SDM QML), Levy-Brownian GLS, AR sets and the LFUR test of Mueller and Watson (2024) on the commune map (Table 5, panels A-B, rows without F). Output: stdout."""
from vn_common import *
from lib import ols_batch, tsls_batch, lbm_cov, dist
from scipy.linalg import cholesky, solve_triangular
from mc7_true_effects import qml
from mc9_size_fn import gls
from scipy import stats
lam = lam_W(); S01 = (S_km - S_km.min(0)) / (S_km - S_km.min(0)).max()
print(f"n {n}, h {H_KM:.3f} km, mean neighbors {deg.mean():.2f}", flush=True)
SL = lbm_cov(S01 + .5); L = cholesky(SL + 1e-12 * np.eye(n), lower=True); Li = solve_triangular(L, np.eye(n), lower=True); del L
D = dist(S01); np.fill_diagonal(D, 0); rng = np.random.default_rng(80)
def lfur(v, Xr=None, q=15, B=20000):
    Xr = np.ones((n, 1)) if Xr is None else np.column_stack([np.ones(n), Xr]); Q = np.linalg.qr(Xr)[0]
    M = lambda K: (lambda T: T - Q @ (Q.T @ T))((K - (K @ Q) @ Q.T)); w, R = np.linalg.eigh(M(SL)); R = R[:, -q:] * n ** .5; O0 = R.T @ SL @ R; e = rng.normal(size=(B, q)); Z0 = e @ np.linalg.cholesky(O0).T
    def power(c):
        Oa = R.T @ (np.exp(-c * D) / (2 * c)) @ R; st = lambda Z: np.einsum('bi,bi->b', Z @ np.linalg.inv(O0), Z) / np.einsum('bi,bi->b', Z @ np.linalg.inv(Oa), Z); s0 = st(Z0); cv = np.quantile(s0, .95)
        return np.mean(st(e @ np.linalg.cholesky(Oa).T) > cv), st, s0, cv
    a, b = .1, 200.
    for _ in range(14):
        c = (a * b) ** .5; pw, *_ = power(c); a, b = (c, b) if pw < .5 else (a, c)
    pw, st, s0, cv = power(c); s = st((R.T @ v).T)[0]; return s, cv, np.mean(s0 >= s), c
grid_rho = np.round(np.arange(-.95, 1.2, .01), 2)
for yk, y in Y.items():
    print("########", yk, flush=True)
    if yk == "y1": print(" LFUR y: stat, 5% cv, p, c_a", *np.round(lfur(y), 3), flush=True)
    Wy = W @ y
    for xk, x in X.items():
        Wx = W @ x; W2 = W @ Wx; dd = Wx - x
        kh = -(x * dd).sum() / (((dd - dd.mean()) ** 2).sum() - (x * dd).sum() ** 2 / (x * x).sum()); sr = (x * dd).sum() / (x * x).sum(); own = 1 - kh * (1 + sr)
        print(f"== {yk} {xk} | corr(x,Wx) {np.corrcoef(x[:,0],Wx[:,0])[0,1]:.3f} corr(y,Wy) {np.corrcoef(y[:,0],Wy[:,0])[0,1]:.3f} | kappa hat {kh:.3f} Sxd/Sxx {sr:.3f} own weight {own:.3f}")
        if yk == "y1": print("  LFUR x", *np.round(lfur(x), 3), "| LFUR residual y on x", *np.round(lfur(y, x), 3), flush=True)
        b, t = ols_batch(y, [x]); cu = b[0, 0]; print(f"  OLS slope {b[0,0]:.3f} (t {t[0,0]:.1f})")
        b, t = ols_batch(y, [x, Wx]); print(f"  SLX OLS own {b[0,0]:.3f} (t {t[0,0]:.1f}) neighbor {b[1,0]:.3f} (t {t[1,0]:.1f}) total {b.sum():.3f} | theta/kappa {b[1,0]/kh:.3f}")
        b, v = tsls_batch(y, Wy, [x], [Wx, W2]); r, be = b[0]; T0 = (1 / (1 - r * lam)).mean(); print(f"  SAR 2SLS rho {r:.3f} (t {r/v[0,0,0]**.5:.1f}) slope {be:.3f} total {be/(1-r):.3f} direct {be*T0:.3f}")
        r, bb = qml(y, Wy, [x], lam); r = r[0]; T0 = (1 / (1 - r * lam)).mean(); print(f"  SAR QML rho {r:.3f} slope {bb[0,0]:.3f} total {bb[0,0]/(1-r):.3f} direct {bb[0,0]*T0:.3f}")
        r, bb = qml(y, Wy, [x, Wx], lam); r = r[0]; T0 = (1 / (1 - r * lam)).mean(); T1 = (lam / (1 - r * lam)).mean(); ad = bb[0, 0] * T0 + bb[1, 0] * T1; at = bb.sum() / (1 - r)
        print(f"  SDM QML rho {r:.3f} b {bb[0,0]:.3f} theta {bb[1,0]:.3f} direct {ad:.3f} indirect {at-ad:.3f} total {at:.3f}")
        o = Li @ np.ones(n); p = lambda Am: Am - np.outer(o, o @ Am) / (o @ o); Xg = np.column_stack([p(Li @ x), p(Li @ Wx)]); Yg = p(Li @ y)[:, 0]; G = np.linalg.inv(Xg.T @ Xg); bg = G @ Xg.T @ Yg; eg = Yg - Xg @ bg; s2 = eg @ eg / (n - 3); se = np.sqrt(s2 * np.diag(G))
        print(f"  LBM-GLS own {bg[0]:.3f} ({se[0]:.3f}) neighbor {bg[1]:.3f} ({se[1]:.3f}) total {bg.sum():.3f} ({np.sqrt(s2*G.sum()):.3f})", flush=True)
        Yr = y - Wy * grid_rho; Xr = [np.repeat(a, len(grid_rho), 1) for a in (x, Wx, W2)]; _, r1 = gls(Yr, Xr, Li); _, r2 = gls(Yr, Xr[:1], Li); F = (r2 - r1) / 2 / (r1 / (n - 4)); cs = grid_rho[F < stats.f.ppf(.95, 2, n - 4)]
        print("  AR 95% set (LBM-GLS):", (cs.min(), cs.max(), len(cs)) if len(cs) else "empty", "min F %.2f at %.2f" % (F.min(), grid_rho[F.argmin()]), flush=True)
