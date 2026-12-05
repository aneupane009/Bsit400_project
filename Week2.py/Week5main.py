"""Week 5: estimate demand for a new hypothetical region between existing data points.

Design note: D is NOT a single-valued function of G alone (it also depends on P), so
interpolating D vs G gives poor results (shown in section 1). The observations lie on a
development path ordered by year t, so we interpolate P(t), G(t), D(t) along t.
"""
from pathlib import Path
import sys

import numpy as np

project_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_dir))

from Week1.Datainput import read_rows
from Interpolation import *

rows = read_rows(project_dir / "Nepal_model_ready.csv")
t = [float(r["Year"]) for r in rows]
P = [float(r["P_millions"]) for r in rows]
G = [float(r["G_thousands"]) for r in rows]
D = [float(r["D_TWh"]) for r in rows]

def loo(x, y, k, lo=1, hi=None):
    hi = hi or len(x) - 1
    e = [local_interp(x[:i] + x[i+1:], y[:i] + y[i+1:], x[i], k) - y[i] for i in range(lo, hi)]
    return np.sqrt(np.mean(np.square(e)))

# 1) Why not interpolate D against G alone?
order = sorted(range(44), key=lambda i: G[i])
Gs, Ds = [G[i] for i in order], [D[i] for i in order]
print("1) LOO RMSE, D vs G only (k=3): %.3f TWh  <- poor (P ignored)" % loo(Gs, Ds, 3))

# 2) Lagrange == Newton check
sx, sy = t[20:24], D[20:24]; x0 = 1992.5
cf = divided_differences(sx, sy)
print(f"\n2) D(t={x0}): Lagrange={lagrange(sx,sy,x0):.6f}  Newton={newton_eval(sx,cf,x0):.6f}")
print("   divided-difference coeffs:", [round(c, 5) for c in cf])

# 3) Leave-one-out: number of local nodes vs error, D(t)
print("\n3) LOO RMSE of D(t) by local nodes k (interior points):")
for k in (2, 3, 4, 5, 6, 8):
    print(f"   k={k}: {loo(t, D, k):.4f} TWh")

# 4) Hypothetical in-between regions (fractional years), k=4
c = np.linalg.lstsq(np.array([[1, p, g] for p, g in zip(P, G)]), np.array(D), rcond=None)[0]
print("\n4) Hypothetical regions between observed states (k=4):")
print("   t       P(M)    G(kUSD)  D_interp  D_regression")
for tt in (1975.5, 1992.5, 2000.5, 2008.5, 2012.5):
    p, g, d = (local_interp(t, v, tt, 4) for v in (P, G, D))
    print(f"   {tt:.1f}  {p:7.3f}  {g:7.4f}  {d:8.3f}  {c[0]+c[1]*p+c[2]*g:8.3f}")

# 5) Runge demonstration: one global polynomial through 11 nodes
sub = list(range(0, 44, 4)); gx = [t[i] for i in sub]; gy = [D[i] for i in sub]
cf_all = divided_differences(gx, gy)
probe = 2012.5
print(f"\n5) Global 11-node polynomial at t={probe:.0f}: {newton_eval(gx,cf_all,probe):.3f} TWh "
      f"| local k=4: {local_interp(t,D,probe,4):.3f}")