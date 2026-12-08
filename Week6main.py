"""Week 6: train the global model by minimising E = sum of squared residuals."""
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Week1.Datainput import read_rows
from Regression import RegressionEngine

rows = read_rows(PROJECT_ROOT / "Nepal_model_ready.csv")
P = [float(r["P_millions"]) for r in rows]
G = [float(r["G_thousands"]) for r in rows]
D = [float(r["D_TWh"]) for r in rows]
Pz = [float(r["P_z"]) for r in rows]; Gz = [float(r["G_z"]) for r in rows]; Dz = [float(r["D_z"]) for r in rows]

designs = {
    "A  linear      D=b0+b1P+b2G":        [[1, p, g] for p, g in zip(P, G)],
    "B  quadratic   D=b0+b1P+b2G+b3G^2":  [[1, p, g, g*g] for p, g in zip(P, G)],
    "C  interaction D=b0+b1P+b2G+b3PG":   [[1, p, g, p*g] for p, g in zip(P, G)],
}
eng = {}
print("Model                                 k      E (SSE)     RMSE    coefficients")
for name, X in designs.items():
    e = RegressionEngine(); e.fit(X, D); eng[name] = e
    E = e.sse(D, e.predict(X))
    print(f"{name:36s} {len(X[0])}  {E:10.4f}  {math.sqrt(E/len(D)):7.4f}  {[round(b,5) for b in e.beta]}")

# --- Proof that the solution minimises E: perturb the optimum and E must go up
eA = eng[list(designs)[0]]; XA = designs[list(designs)[0]]
E0 = eA.sse(D, eA.predict(XA))
print("\nPerturbation test (model A), E at optimum = %.5f" % E0)
for j in range(3):
    for d in (-0.01, 0.01):
        b = eA.beta[:]; b[j] *= (1 + d)
        Ej = RegressionEngine.sse(D, [sum(x*bb for x, bb in zip(row, b)) for row in XA])
        print(f"  beta{j} {d:+.0%} -> E = {Ej:.5f}  (increase {Ej-E0:+.5f})")

# --- Solver agreement: GJ vs LU vs numpy vs gradient descent (standardised)
lu = RegressionEngine("lu"); lu.fit(XA, D)
npb = np.linalg.lstsq(np.array(XA), np.array(D), rcond=None)[0]
print("\nGJ vs LU max diff   :", max(abs(a-b) for a, b in zip(eA.beta, lu.beta)))
print("GJ vs numpy max diff:", np.max(np.abs(np.array(eA.beta) - npb)))
Xz = [[1, p, g] for p, g in zip(Pz, Gz)]
gd = RegressionEngine().gradient_descent(Xz, Dz)
ez = RegressionEngine(); ez.fit(Xz, Dz)
print("Standardised: normal-eq", [round(b,5) for b in ez.beta], "\n              grad-desc ", [round(b,5) for b in gd])

# --- Why standardise? conditioning of X^T X
Xr = np.array(XA); Xs = np.array(Xz)
print("\ncond(X^T X)  raw units: %.3e   standardised: %.3e" % (np.linalg.cond(Xr.T @ Xr), np.linalg.cond(Xs.T @ Xs)))

# --- Residual summary of model A
res = eA.residuals(XA, D)
print("\nResiduals (model A): mean=%.2e  min=%.3f  max=%.3f" % (np.mean(res), min(res), max(res)))
yrs = [int(r["Year"]) for r in rows]
big = sorted(zip(res, yrs), key=lambda t: -abs(t[0]))[:3]
print("Largest residuals (TWh, year):", [(round(r, 3), y) for r, y in big])
