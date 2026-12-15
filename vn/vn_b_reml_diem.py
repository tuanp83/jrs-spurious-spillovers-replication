"""Estimated error law for the placebo study: REML of log light on (1,x,Wx) over the isotropic variogram grid of code/fgls.py. Writes results/vn/luat_uoc_luong.json."""
from vn_common import *
import json, time
from scipy.linalg import solve_triangular
from fgls import HG, TG, NG
D2m = D2(); y = Y["y1"]; memo = {}
def fit(par, Xs, key):
    if (key, par) in memo: return memo[key, par]
    H, tau, nz = par; K = kern(D2m, H, tau); K[np.diag_indices(n)] += nz; L = np.linalg.cholesky(K); del K
    Xm = np.column_stack([np.ones(n)] + Xs); Li = lambda b: solve_triangular(L, b, lower=True, check_finite=False); Xw = Li(Xm); yw = Li(y)[:, 0]
    Am = Xw.T @ Xw; b = np.linalg.solve(Am, Xw.T @ yw); rss = ((yw - Xw @ b) ** 2).sum(); N = n - Xm.shape[1]
    l = -np.log(np.diag(L)).sum() - .5 * np.linalg.slogdet(Am)[1] - .5 * N * np.log(rss); memo[key, par] = (l, b, rss / N * np.linalg.inv(Am), np.sqrt(rss / N)); return memo[key, par]
out = {}
for xk, x in X.items():
    Xs = [x, W @ x]; G_ = [HG, TG, NG]; cur = [4, 0, 0]; mk = lambda c: (HG[c[0]], TG[c[1]], float(NG[c[2]])); best = -np.inf; t0 = time.time()
    def tr(c):
        global best, cur
        try: l = fit(mk(c), Xs, xk)[0]
        except np.linalg.LinAlgError: return
        if l > best + 1e-9: best, cur = l, list(c)
    tr(cur)
    while True:
        old = list(cur)
        for k in (2, 0, 1, 2, 0):
            for j in range(len(G_[k])): c = list(cur); c[k] = j; tr(c)
        base = list(cur)
        for dj in np.ndindex(3, 3, 3):
            c = [base[i] + dj[i] - 1 for i in range(3)]
            if all(0 <= c[i] < len(G_[i]) for i in range(3)): tr(c)
        print('  ..', xk, mk(cur), round(best, 2), f'{time.time()-t0:.0f}s', flush=True)
        if cur == old: break
    l, b, Vb, sg = fit(mk(cur), Xs, xk); se = np.sqrt(np.diag(Vb))
    print(f"{xk}: FGLS(point) own {b[1]:.3f} ({se[1]:.3f}) neighbor {b[2]:.3f} ({se[2]:.3f}) l {l:.2f} par (H,tau,noise) {mk(cur)} sigma {sg:.4f} | edge H {cur[0] in (0,len(HG)-1)} tau {cur[1] in (0,len(TG)-1)} noise {cur[2] in (0,len(NG)-1)}", flush=True)
    out[xk] = dict(par=mk(cur), sigma=float(sg), l=float(l))
json.dump(out, open(os.path.join(OUT, "luat_uoc_luong.json"), "w"), indent=1)
