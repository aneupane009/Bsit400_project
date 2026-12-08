"""Week 7: reliability analysis, PO plot, error propagation."""
import math, random
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Week1.Datainput import read_rows
from Regression import RegressionEngine
from validation import (
    adj_r_squared,
    aic,
    coef_std_errors,
    loo_cv_rmse,
    propagate_inputs,
    rmse,
    r_squared,
)

rows = read_rows(PROJECT_ROOT / "Nepal_model_ready.csv")
yr = [int(r["Year"]) for r in rows]
P = [float(r["P_millions"]) for r in rows]
G = [float(r["G_thousands"]) for r in rows]
D = [float(r["D_TWh"]) for r in rows]
m = len(D)
designs = {
    "A linear":      [[1, p, g] for p, g in zip(P, G)],
    "B quadratic G": [[1, p, g, g*g] for p, g in zip(P, G)],
    "C interaction": [[1, p, g, p*g] for p, g in zip(P, G)],
}
fits = {}
print("1) GOODNESS OF FIT")
print(f"{'model':14s} k    R2     adjR2   RMSE    AIC     LOO-RMSE")
for n, X in designs.items():
    e = RegressionEngine(); e.fit(X, D); yh = e.predict(X); k = len(X[0]); fits[n] = (e, yh)
    r2 = r_squared(D, yh)
    print(f"{n:14s} {k}  {r2:.4f}  {adj_r_squared(r2,m,k):.4f}  {rmse(D,yh):.4f}  {aic(D,yh,k):7.2f}  {loo_cv_rmse(X,D):.4f}")

# --- out-of-time test: train 1971-2000, test 2001-2014 (extrapolation in GDP)
print("\n2) OUT-OF-TIME TEST (train 1971-2000, test 2001-2014)")
cut = yr.index(2001)
for n, X in designs.items():
    e = RegressionEngine(); e.fit(X[:cut], D[:cut])
    print(f"  {n:14s} test RMSE = {rmse(D[cut:], e.predict(X[cut:])):.4f} TWh   test R2 = {r_squared(D[cut:], e.predict(X[cut:])):.4f}")

# --- parameter uncertainty (model A)
eA, yhA = fits["A linear"]; XA = designs["A linear"]
se, s2, inv = coef_std_errors(XA, D, eA.beta)
print("\n3) COEFFICIENT STANDARD ERRORS (model A)")
for nm, b, s in zip(("b0", "b1 (P)", "b2 (G)"), eA.beta, se):
    print(f"  {nm:7s} = {b:9.5f} +/- {s:.5f}   (t = {b/s:.1f})")
print(f"  residual sigma = {math.sqrt(s2):.4f} TWh")

# --- error propagation from census-type input errors
print("\n4) ERROR PROPAGATION (assumed input errors: 1.5% on P, 5% on G)")
b = eA.beta
for y0 in (1990, 2000, 2014):
    i = yr.index(y0); sP, sG = 0.015 * P[i], 0.05 * G[i]
    tP, tG, sD = propagate_inputs(b, P[i], G[i], sP, sG)
    random.seed(1); mc = [b[0] + b[1]*random.gauss(P[i], sP) + b[2]*random.gauss(G[i], sG) for _ in range(100000)]
    print(f"  {y0}: D={D[i]:.3f}  analytic s_D={sD:.4f} (P:{tP:.4f}, G:{tG:.4f})  Monte-Carlo s_D={np.std(mc):.4f}  rel={sD/D[i]:.1%}")
print("  Sensitivity: how a 1% error in P or G moves the model forecast at 2014 (P=26.9M, G=0.743):")
print(f"    +1% P -> {b[1]*P[-1]*0.01:+.4f} TWh ;  +1% G -> {b[2]*G[-1]*0.01:+.4f} TWh")
# break-even GDP sensitivity: G* = (D* - b0 - b1 P*)/b2
Pn, Dn = 30.0, 5.0; Gst = (Dn - b[0] - b[1]*Pn) / b[2]
sGst = b[1] * 0.015 * Pn / b[2]
print(f"  Break-even GDP (P*=30M, D*=5 TWh): G* = {Gst:.4f} +/- {sGst:.4f} thousand USD from a 1.5% census error in P")

# --- plots
cols = {"A linear": "tab:blue", "B quadratic G": "tab:orange", "C interaction": "tab:green"}
fig, ax = plt.subplots(figsize=(5.5, 5.2))
lim = [0, max(D) * 1.05]; ax.plot(lim, lim, "k--", lw=1, label="perfect (y = x)")
for n, (e, yh) in fits.items():
    ax.scatter(D, yh, s=18, alpha=.75, color=cols[n], label=f"{n} (R²={r_squared(D,yh):.3f})")
ax.set_xlabel("Observed demand (TWh)"); ax.set_ylabel("Predicted demand (TWh)")
ax.set_title("Predicted vs Observed (PO) plot"); ax.legend(fontsize=8); ax.set_aspect("equal"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("po_plot.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.3))
ax.plot(yr, D, "ko", ms=4, label="Observed")
for n, (e, yh) in fits.items():
    ax.plot(yr, yh, color=cols[n], lw=1.6, label=n)
sdA = math.sqrt(s2); ax.fill_between(yr, [v - 2*sdA for v in yhA], [v + 2*sdA for v in yhA], color="tab:blue", alpha=.12, label="A ±2σ band")
ax.set_xlabel("Year"); ax.set_ylabel("Electricity demand (TWh)"); ax.set_title("Best-fit regression vs observed, Nepal 1971–2014")
ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig("best_fit.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
res = [a - c for a, c in zip(D, yhA)]
ax[0].scatter(yhA, res, s=18); ax[0].axhline(0, color="k", lw=1); ax[0].set_xlabel("Fitted (TWh)"); ax[0].set_ylabel("Residual (TWh)"); ax[0].set_title("Residuals vs fitted (model A)")
ax[1].bar(yr, res, color="tab:blue"); ax[1].axhline(0, color="k", lw=1); ax[1].set_xlabel("Year"); ax[1].set_title("Residuals over time (model A)")
for a in ax: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig("residuals.png", dpi=160); plt.close(fig)
print("\nSaved: po_plot.png, best_fit.png, residuals.png")
