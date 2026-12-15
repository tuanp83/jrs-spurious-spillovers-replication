"""Diagnostics of Section 3 for any regressor x and weight matrix W (dense or scipy.sparse), before the outcome is used.

    from spillcheck import kappa_diag
    d = kappa_diag(x, W)          # dict: kappa_hat, Sxd_Sxx, Sdd_Sxx, own_weight
    d["kappa_hat"] * c            # part of the SLX neighbor coefficient produced by a spurious slope c, equation (9)
    theta_hat / d["kappa_hat"]    # spurious slope that alone would produce an estimated neighbor coefficient theta_hat

With control variables Z, pass x and W @ x - x residualized on (1, Z) through the arguments x and dx."""
import numpy as np

def kappa_diag(x, W=None, dx=None):
    x = np.asarray(x, float).ravel()
    if dx is None: dx = np.asarray(W @ x).ravel() - x
    xt = x - x.mean(); dt = dx - dx.mean()
    Sxx = xt @ xt; Sxd = xt @ dx; Sdd = dt @ dt; den = Sdd - Sxd ** 2 / Sxx
    k = -Sxd / den
    return dict(kappa_hat=k, Sxd_Sxx=Sxd / Sxx, Sdd_Sxx=Sdd / Sxx, own_weight=(Sdd + Sxd) / den)

if __name__ == "__main__":   # rook lattice, Levy-Brownian x; kappa_hat tends to kappa_W = 1.26 as m grows (1.45 at m = 32)
    from lib import grid, W_lattice, lbm_cov
    m = 32; S = grid(m, 2)[0]; W = W_lattice(m, 2, "rook"); L = np.linalg.cholesky(lbm_cov(S + .5) + 1e-12 * np.eye(m * m))
    x = L @ np.random.default_rng(0).normal(size=m * m); print(kappa_diag(x, W))
