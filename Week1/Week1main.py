"""Week 1 driver: input -> normal equations -> solve -> break-even GDP."""
from pathlib import Path

import numpy as np
from Datainput import *
from Linearsolver import gauss_jordan, lu_solve
from Rootfinder import bisection, newton

project_dir = Path(__file__).resolve().parent.parent
rows = read_rows(project_dir / "Nepal_model_ready.csv")
sc = read_scaling(project_dir / "scaling_constants.csv")

# ---- Model 1: linear, physical units
A, b = build_design(rows)
aug = normal_equations(A, b)
c_gj, c_lu = gauss_jordan(aug), lu_solve(aug)
c_np = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
print("Linear  GJ :", c_gj); print("Linear  LU :", c_lu); print("numpy check:", c_np)
print("max |GJ-numpy| =", np.max(np.abs(np.array(c_gj) - c_np)))

# ---- Model 1 (z-scored)
Az, bz = build_design(rows, scaled=True)
cz = gauss_jordan(normal_equations(Az, bz)); print("Standardised coeffs:", cz)

# ---- Fit stats (preview of week 7)
pred = np.array(A) @ np.array(c_gj); obs = np.array(b)
r2 = 1 - ((obs - pred) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()
print("R2 (linear) =", r2, " RMSE =", np.sqrt(((obs - pred) ** 2).mean()))
print("corr(P,G) =", np.corrcoef(np.array(A)[:, 1], np.array(A)[:, 2])[0, 1])

# ---- Model 2: quadratic in G
Aq, bq = build_design(rows, quadratic_G=True)
cq = gauss_jordan(normal_equations(Aq, bq))
predq = np.array(Aq) @ np.array(cq)
r2q = 1 - ((obs - predq) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()
print("Quadratic coeffs:", cq, " R2 =", r2q)

# ---- Break-even GDP: solve D(P,G) - D_target = 0
P_new, D_target = 30.0, 5.0     # 30 M people, 5 TWh target
lin = lambda G: c_gj[0] + c_gj[1] * P_new + c_gj[2] * G - D_target
G_closed = (D_target - c_gj[0] - c_gj[1] * P_new) / c_gj[2]
G_bis, nb = bisection(lin, 0.0, 5.0)
print(f"\nLinear: closed form G*={G_closed:.5f}, bisection={G_bis:.5f} ({nb} it)")
quad = lambda G: cq[0] + cq[1] * P_new + cq[2] * G + cq[3] * G * G - D_target
dquad = lambda G: cq[2] + 2 * cq[3] * G
Gv = -cq[2] / (2 * cq[3])      # vertex: quadratic is increasing for G > Gv
G_qb, nqb = bisection(quad, Gv, 5.0)
G_qn, nqn = newton(quad, dquad, 1.0)
print(f"Quadratic: bisection={G_qb:.5f} ({nqb} it), Newton={G_qn:.5f} ({nqn} it)")
for T in (3, 4, 5, 6):
    f = lambda G, T=T: cq[0] + cq[1]*P_new + cq[2]*G + cq[3]*G*G - T
    print(f"  target {T} TWh -> break-even GDP pc = {bisection(f,Gv,5)[0]*1000:,.0f} USD")