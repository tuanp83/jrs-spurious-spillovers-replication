"""Boundary check of the grid in H: adds cells (H,tau) = (0.01,0.7), (0.005,0.7), (0.025,0.35), (0.025,1.05) to results/vn/luoi_state.pkl."""
import os, sys, pickle
from vn_c_luoi import cell, save, STATE
st = pickle.load(open(STATE, "rb"))
for H, tau in [(0.01, 0.7), (0.005, 0.7), (0.025, 0.35), (0.025, 1.05)]:
    if (H, tau) not in st["done"]: cell(st, H, tau); save(st)
print("done2", file=sys.stderr, flush=True)
