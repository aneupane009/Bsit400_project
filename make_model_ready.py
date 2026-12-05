"""
Builds Nepal_model_ready.csv from Nepal_clean.csv.
Nepal_clean.csv is NOT modified - every original value is kept as is.
Only extra, reversible, rescaled columns are ADDED (z-scores), because
raw P (12-27), G (0.07-0.74) and G^2 (0.005-0.55) differ in size, which
makes the normal equations badly conditioned (cond ~ 4 million).

Usage: python make_model_ready.py
"""
import numpy as np
import pandas as pd

d = pd.read_csv("Nepal_clean.csv")          # untouched source

# keep original columns, add z-scored copies
stats = {}
for col, new in [("P_millions", "P_z"), ("G_thousands", "G_z"), ("D_TWh", "D_z")]:
    m, s = d[col].mean(), d[col].std(ddof=0)
    stats[col] = (m, s)
    d[new] = (d[col] - m) / s

d.to_csv("Nepal_model_ready.csv", index=False)
pd.DataFrame(stats, index=["mean", "std"]).T.to_csv("scaling_constants.csv")

# ---- helper for your Week 6 code: fit in z-space, convert back -------------
def fit_scaled(P, G, D):
    """Fit D = c0 + c1*P + c2*G + c3*G^2 using standardized variables,
    then return coefficients in ORIGINAL units (P millions, G thousands, D TWh)."""
    mP, sP = P.mean(), P.std(ddof=0)
    mG, sG = G.mean(), G.std(ddof=0)
    mD, sD = D.mean(), D.std(ddof=0)
    zP, zG, zD = (P - mP) / sP, (G - mG) / sG, (D - mD) / sD
    A = np.column_stack([np.ones_like(zP), zP, zG, zG**2])
    # normal equations A^T A b = A^T y  (swap np.linalg.solve for YOUR
    # Gauss-Jordan / LU solver from Week 3)
    b = np.linalg.solve(A.T @ A, A.T @ zD)
    b = b * sD; b[0] += mD                      # undo D scaling
    c3 = b[3] / sG**2
    c2 = b[2] / sG - 2 * b[3] * mG / sG**2
    c1 = b[1] / sP
    c0 = b[0] - b[1] * mP / sP - b[2] * mG / sG + b[3] * mG**2 / sG**2
    return np.array([c0, c1, c2, c3])

if __name__ == "__main__":
    P, G, D = d.P_millions.values, d.G_thousands.values, d.D_TWh.values
    c_scaled = fit_scaled(P, G, D)
    A = np.column_stack([np.ones_like(P), P, G, G**2])
    c_raw = np.linalg.lstsq(A, D, rcond=None)[0]
    print("coeffs via scaled fit :", c_scaled)
    print("coeffs via raw lstsq  :", c_raw)
    print("max difference        :", np.abs(c_scaled - c_raw).max())
    print("cond(A) raw           :", np.linalg.cond(A))
    Az = np.column_stack([np.ones_like(P), d.P_z, d.G_z, d.G_z**2])
    print("cond(A) scaled        :", np.linalg.cond(Az))
