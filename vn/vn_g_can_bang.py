"""Balance condition (Proposition A.2) on the commune map, as in code/mc10_balance.py; R=200."""
from vn_common import *
from scipy.linalg import cholesky
from lib import lbm_cov
rng = np.random.default_rng(1010); R = 200
S01 = (S_km - S_km.min(0)) / (S_km - S_km.min(0)).max(); h = np.sqrt(np.prod(S01.max(0) - S01.min(0)) / n)
L = cholesky(lbm_cov(S01 + .5) + 1e-11 * np.eye(n), lower=True)
Xs, Us = [(lambda a: a - a.mean(0))(L @ rng.normal(size=(n, R))) for _ in (0, 1)]; WX = W @ Xs
f = lambda Z: ((W @ (Xs * Z)) - Xs * Z + WX * Z - Xs * (W @ Z)).sum(0) / (n * h)
print(f"n {n} h {h:.4f} | rms x {np.sqrt((f(Xs) ** 2).mean()):.3f} | rms u {np.sqrt((f(Us) ** 2).mean()):.3f}")
