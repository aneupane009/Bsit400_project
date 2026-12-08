"""Input Module: reads regional data into an augmented matrix [A | b].

Model (physical units):  D = b0 + b1*P + b2*G
  D : electricity demand (TWh)        <- the "sales volume" analogue
  P : population (millions)
  G : GDP per capita (thousand USD)
Both raw and z-scored (standardised) systems can be built.
"""
import csv


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_scaling(path):
    """Returns {'P_millions': (mean, std), ...}"""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[r[""]] = (float(r["mean"]), float(r["std"]))
    return out


def build_design(rows, scaled=False, quadratic_G=False):
    """Pseudocode:
        FOR each row i:  A[i] = [1, P_i, G_i (, G_i^2)] ;  b[i] = D_i
    Returns A (m x n list of lists) and b (length m)."""
    pk, gk, dk = ("P_z", "G_z", "D_z") if scaled else ("P_millions", "G_thousands", "D_TWh")
    A, b = [], []
    for r in rows:
        row = [1.0, float(r[pk]), float(r[gk])]
        if quadratic_G:
            row.append(float(r[gk]) ** 2)
        A.append(row)
        b.append(float(r[dk]))
    return A, b


def augment(A, b):
    return [A[i][:] + [b[i]] for i in range(len(A))]


def normal_equations(A, b):
    """Square system (A^T A | A^T b) so Gauss-Jordan/LU can be applied to m > n data."""
    m, n = len(A), len(A[0])
    N = [[sum(A[k][i] * A[k][j] for k in range(m)) for j in range(n)] for i in range(n)]
    r = [sum(A[k][i] * b[k] for k in range(m)) for i in range(n)]
    return augment(N, r)