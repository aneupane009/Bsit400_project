"""Week 8: final integration - every number on the results slides comes from here.

Run from the project folder:   python Week8/final_results.py

1) Train 1971-2000, test 2001-2014 for models A, B, C (our Regression Engine).
2) Best model C refit on all 44 years -> break-even GDP per capita for
   P* = 30 million people and D* = 5 TWh, with closed form, bisection and Newton.
3) Bootstrap (1,000 resamples, seed 42) -> 95% range of the break-even GDP.
4) Bootstrap of the training years -> how often C beats A on the test years.
5) Error propagation of census errors (1.5% on P, 5% on G) through model C.
6) Figures for the report and slides (saved in figures/).
"""
import math
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Week7"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Week1.Datainput import read_rows
from Week1.Rootfinder import bisection, newton
from Regression import RegressionEngine
from validation import r_squared, rmse

FIG = PROJECT_ROOT / "figures"
FIG.mkdir(exist_ok=True)

rows = read_rows(PROJECT_ROOT / "Nepal_model_ready.csv")
yr = [int(r["Year"]) for r in rows]
P = [float(r["P_millions"]) for r in rows]
G = [float(r["G_thousands"]) for r in rows]
D = [float(r["D_TWh"]) for r in rows]
m = len(D)
cut = yr.index(2001)                      # first test year

DESIGN = {
    "A linear":      lambda p, g: [1.0, p, g],
    "B quadratic G": lambda p, g: [1.0, p, g, g * g],
    "C interaction": lambda p, g: [1.0, p, g, p * g],
}
X = {n: [f(p, g) for p, g in zip(P, G)] for n, f in DESIGN.items()}


def fit(name, idx):
    e = RegressionEngine()
    e.fit([X[name][i] for i in idx], [D[i] for i in idx])
    return e


# ---------------------------------------------------------------- 0) conditioning
import numpy as np                        # only used to MEASURE cond(X^T X), not to solve
print("0) CONDITION NUMBER OF X^T X  (raw units vs every column z-scored)")
for n in DESIGN:
    Xr = np.array(X[n]); Xs = Xr.copy()
    Xs[:, 1:] = (Xr[:, 1:] - Xr[:, 1:].mean(0)) / Xr[:, 1:].std(0)
    print(f"   {n:14s} raw {np.linalg.cond(Xr.T @ Xr):>12,.0f}   z-scored {np.linalg.cond(Xs.T @ Xs):>8,.1f}")

# ---------------------------------------------------------------- 1) model choice
print("1) OUT-OF-TIME TEST  (train 1971-2000, test 2001-2014; errors = RMSE in TWh)")
print(f"   {'model':14s} R2 train  train RMSE  test RMSE  test R2")
train, test = list(range(cut)), list(range(cut, m))
models = {}
for n in DESIGN:
    e = fit(n, train); models[n] = e
    yh = e.predict(X[n])
    print(f"   {n:14s} {r_squared(D[:cut], yh[:cut]):.3f}    {rmse(D[:cut], yh[:cut]):.3f}       "
          f"{rmse(D[cut:], yh[cut:]):.2f}      {r_squared(D[cut:], yh[cut:]):+.2f}")
ratio = rmse(D[cut:], models['A linear'].predict(X['A linear'])[cut:]) / \
        rmse(D[cut:], models['C interaction'].predict(X['C interaction'])[cut:])
print(f"   C test error is {ratio:.1f}x smaller than A")

# ---------------------------------------------------------------- 2) break-even GDP
P_star, D_star = 30.0, 5.0
C = fit("C interaction", range(m))        # final model uses all 44 years
b = C.beta
print("\n2) FINAL MODEL C (all 44 years):  D = b0 + b1 P + b2 G + b3 P G")
print("   b =", [round(v, 5) for v in b])
print(f"   dD/dG = b2 + b3 P > 0 only when P > {-b[2] / b[3]:.1f} million people")

f = lambda g: b[0] + b[1] * P_star + b[2] * g + b[3] * P_star * g - D_star
df = lambda g: b[2] + b[3] * P_star       # constant: for fixed P, model C is a straight line in G
G_exact = (D_star - b[0] - b[1] * P_star) / (b[2] + b[3] * P_star)
G_bis, n_bis = bisection(f, 0.0, 5.0)
G_new, n_new = newton(f, df, 1.0)
print(f"   closed form G* = {G_exact * 1000:.1f} USD")
print(f"   bisection   G* = {G_bis * 1000:.1f} USD ({n_bis} iterations)")
print(f"   Newton      G* = {G_new * 1000:.1f} USD ({n_new} iterations: exact after one step, the next confirms)")
print(f"   NOTE: extrapolation - data max P = {max(P):.1f} M, max G = {max(G) * 1000:.0f} USD, max D = {max(D):.2f} TWh")

# ---------------------------------------------------------------- 3) bootstrap range
B = 1000
random.seed(42)
boot = []
for _ in range(B):
    idx = [random.randrange(m) for _ in range(m)]
    bb = fit("C interaction", idx).beta
    boot.append((D_star - bb[0] - bb[1] * P_star) / (bb[2] + bb[3] * P_star))
boot.sort()
lo, hi = boot[int(0.025 * B)], boot[int(0.975 * B) - 1]
print(f"\n3) BOOTSTRAP ({B} resamples of the 44 years, seed 42)")
print(f"   break-even GDP = {G_exact * 1000:.0f} USD, 95% range {lo * 1000:.0f} - {hi * 1000:.0f} USD")
print("   (covers uncertainty in the coefficients only, not census error or future shocks)")

# ---------------------------------------------------------------- 4) is C really better than A?
random.seed(42)
wins = 0
for _ in range(B):
    idx = [random.randrange(cut) for _ in range(cut)]
    eA, eC = fit("A linear", idx), fit("C interaction", idx)
    rA = rmse(D[cut:], eA.predict(X["A linear"][cut:]))
    rC = rmse(D[cut:], eC.predict(X["C interaction"][cut:]))
    wins += rC < rA
print(f"\n4) C beat A on the 2001-2014 test years in {100 * wins / B:.1f}% of {B} resamples of the training years")

# ---------------------------------------------------------------- 5) error propagation (model C)
sP_rel, sG_rel = 0.015, 0.05
print(f"\n5) ERROR PROPAGATION through model C (census errors: {sP_rel:.1%} on P, {sG_rel:.0%} on G)")
print("   sigma_D^2 = (dD/dP sP)^2 + (dD/dG sG)^2,  dD/dP = b1 + b3 G,  dD/dG = b2 + b3 P")
for y0 in (1990, 2000, 2014):
    i = yr.index(y0); sP, sG = sP_rel * P[i], sG_rel * G[i]
    tP, tG = (b[1] + b[3] * G[i]) * sP, (b[2] + b[3] * P[i]) * sG
    sD = math.hypot(tP, tG)
    random.seed(1)
    mc = []
    for _ in range(20000):
        p, g = random.gauss(P[i], sP), random.gauss(G[i], sG)
        mc.append(b[0] + b[1] * p + b[2] * g + b[3] * p * g)
    mu = sum(mc) / len(mc); sd = math.sqrt(sum((v - mu) ** 2 for v in mc) / (len(mc) - 1))
    print(f"   {y0}: D = {D[i]:.3f} TWh   analytic s_D = {sD:.3f}  Monte-Carlo s_D = {sd:.3f}  ({sD / D[i]:.1%})")
# break-even: a 1.5% error in the planning population P*
dGdP = -(b[1] * (b[2] + b[3] * P_star) + b[3] * (D_star - b[0] - b[1] * P_star)) / (b[2] + b[3] * P_star) ** 2
s_Gstar = abs(dGdP) * sP_rel * P_star
print(f"   break-even GDP: a {sP_rel:.1%} error in P* = 30 M moves G* by +/- {s_Gstar * 1000:.0f} USD")

# ---------------------------------------------------------------- 6) figures
cols = {"A linear": "#2b6cb0", "B quadratic G": "#dd6b20", "C interaction": "#2c7a7b"}

fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.plot(yr, D, "ko", ms=4, label="Observed", zorder=3)
for n, e in models.items():
    ax.plot(yr, e.predict(X[n]), color=cols[n], lw=1.8, label=n)
ax.axvspan(2000.5, 2014.5, color="0.9", zorder=0)
ax.text(2007.5, 0.2, "test years\n(never seen)", ha="center", fontsize=9, color="0.35")
ax.set_ylim(-0.5, 9); ax.set_xlabel("Year"); ax.set_ylabel("Electricity demand D (TWh)")
ax.set_title("Best-fit regression curves, trained on 1971-2000")
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "best_fit_train_test.png", dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 5.0))
yhC = models["C interaction"].predict(X["C interaction"])
lim = [0, max(max(D), max(yhC)) * 1.08]
ax.plot(lim, lim, "k--", lw=1, label="perfect fit (y = x)")
ax.scatter(D[:cut], yhC[:cut], s=22, color=cols["C interaction"], label="train 1971-2000")
ax.scatter(D[cut:], yhC[cut:], s=34, facecolors="none", edgecolors="#c05621", lw=1.5, label="test 2001-2014")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("Observed demand (TWh)"); ax.set_ylabel("Predicted demand (TWh)")
ax.set_title("Predicted vs Observed, model C"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "po_plot_modelC.png", dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.hist([v * 1000 for v in boot], bins=40, color=cols["C interaction"], alpha=.85)
for v, ls in ((G_exact, "-"), (lo, "--"), (hi, "--")):
    ax.axvline(v * 1000, color="#c05621", ls=ls, lw=1.6)
ax.set_xlabel("Break-even GDP per capita (USD)"); ax.set_ylabel("Resamples")
ax.set_title("Bootstrap of the break-even GDP (1,000 resamples)"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "bootstrap_breakeven.png", dpi=180); plt.close(fig)
print("\nSaved in figures/: best_fit_train_test.png, po_plot_modelC.png, bootstrap_breakeven.png")
