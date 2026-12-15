"""Common data for the Vietnamese commune application. One BLAS thread."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, "..", "code"); sys.path.insert(0, CODE)
import numpy as np, pandas as pd, scipy.sparse as sp
TEST = os.environ.get("VN_TEST") == "1"
OUT = os.path.join(HERE, "..", "results", "vn_test" if TEST else "vn"); os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(HERE, "..", "data")
d = pd.read_csv(os.path.join(DATA, "vn_communes.csv")).rename(columns={"area_km2": "dt_km2", "industrial_km2": "cn_km2", "motorway_km": "ct_km"})
c = pd.read_csv(os.path.join(DATA, "vn_communes_coords_km.csv")).rename(columns={"component": "thanh_phan"})
assert (d.GID_3.values == c.GID_3.values).all()
e = pd.read_csv(os.path.join(DATA, "vn_queen_pairs.csv")).values - 1
N0 = len(d); A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N0, N0)); assert abs(A - A.T).sum() == 0
keep = (c.thanh_phan == c.thanh_phan.value_counts().idxmax()).values
if TEST:
    keep &= (c.y_km.values > 2300) & (c.y_km.values < 2360) & (c.x_km.values > 560) & (c.x_km.values < 640)
    A1 = A[keep][:, keep]; k1 = np.asarray(A1.sum(1)).ravel() > 0; idx = np.where(keep)[0]; keep[idx[~k1]] = False
A = A[keep][:, keep].tocsr(); d = d[keep].reset_index(drop=True); c = c[keep].reset_index(drop=True); n = len(d)
deg = np.asarray(A.sum(1)).ravel(); W = sp.diags(1 / deg) @ A
S_km = c[["x_km", "y_km"]].values
def nn_median(S):
    from scipy.spatial import cKDTree
    dd, _ = cKDTree(S).query(S, k=2); return np.median(dd[:, 1])
H_KM = nn_median(S_km); S = S_km / H_KM      # distances in units of h
z = lambda a: ((a - a.mean()) / a.std())[:, None]
Y = {"y1": z(np.log(d.rad2024.values + .5)), "y2": z(np.log(d.rad2024.values + .5) - np.log(d.rad2014.values + .5))}
# regressors from the OpenStreetMap extract of 1 January 2024 (start of the outcome year)
X = {"x1": z(d.industrial_km2_240101.values / d.dt_km2.values), "x2": z((d.motorway_km_240101.values > 0) * 1.)}
def lam_W():
    f = os.path.join(OUT, "lam.npy")
    if os.path.exists(f): return np.load(f)
    Ds = sp.diags(deg ** -.5); l = np.linalg.eigvalsh((Ds @ A @ Ds).toarray()); np.save(f, l); return l
def D2():
    q = (S ** 2).sum(1); M = S @ S.T; M *= -2; M += q[:, None]; M += q[None]; np.maximum(M, 0, out=M); np.fill_diagonal(M, 0); return M
def kern(D2m, H, tau):
    """generalized covariance -(D^2+tau^2)^H/2 (units of h), plus a constant for positive definiteness; noise is added outside"""
    K = D2m + tau ** 2; K **= H; K *= -.5; K += (D2m.max() + tau ** 2) ** H * 2; return K
if __name__ == "__main__":
    print("n", n, "h_km", round(H_KM, 3), "mean neighbors", deg.mean().round(2))
