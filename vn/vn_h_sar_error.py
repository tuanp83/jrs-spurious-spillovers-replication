"""Restricted likelihood of an autoregressive error u=(I-rW)^{-1}e compared with the estimated variogram (Appendix S, commune data)."""
from vn_common import *
import pickle
lam = np.sort(lam_W()); st = pickle.load(open(os.path.join(OUT, "grid_state.pkl"), "rb")); J = st["J"]; one = np.ones((n, 1)); I = sp.identity(n, format="csr")
for xk, x in X.items():
    Xm = np.column_stack([x[:, 0], (W @ x)[:, 0]]); y = Y["y1"][:, 0]; best = (-np.inf, None)
    for r in np.round(np.arange(0, .996, .01), 3):
        A = I - r * W; Ay, AX, A1 = A @ y, A @ Xm, A @ one
        def P(v): return v - A1 @ (A1.T @ v) / (A1.T @ A1)        # remove the constant (GLS)
        y_, X_ = P(Ay[:, None])[:, 0], P(AX); XX = X_.T @ X_; b = np.linalg.solve(XX, X_.T @ y_); rss = ((y_ - X_ @ b) ** 2).sum()
        ld = np.log(1 - r * lam).sum()                              # log|A| = -1/2 log|Sigma| (sigma=1)
        l = ld - .5 * np.log((A1.T @ A1)[0, 0] / n) - .5 * np.linalg.slogdet(XX)[1] - .5 * (n - 1 - 2) * np.log(rss)
        if l > best[0]: best = (l, r)
        if r == .95: l95 = l
    lf = J["fgls", "y1", xk].l[0]
    print(f"{xk}: REML variogram {lf:.1f} | autoregressive error r=0.95: {l95:.1f} (lower by {lf-l95:.1f}) | best r {best[1]}: {best[0]:.1f} (lower by {lf-best[0]:.1f})", flush=True)
