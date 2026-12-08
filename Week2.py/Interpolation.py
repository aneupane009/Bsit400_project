"""Interpolation Module (Week 5): Lagrange and Newton divided differences."""


def lagrange(xs, ys, x):
    """P(x) = sum_i y_i * L_i(x),  L_i = prod_{j!=i} (x-x_j)/(x_i-x_j)"""
    total = 0.0
    for i in range(len(xs)):
        L = 1.0
        for j in range(len(xs)):
            if j != i:
                L *= (x - xs[j]) / (xs[i] - xs[j])
        total += ys[i] * L
    return total


def divided_differences(xs, ys):
    """Returns Newton coefficients c_k = f[x0..xk] (top edge of the table)."""
    n = len(xs)
    coef = list(ys)
    for k in range(1, n):
        for i in range(n - 1, k - 1, -1):
            coef[i] = (coef[i] - coef[i - 1]) / (xs[i] - xs[i - k])
    return coef


def newton_eval(xs, coef, x):
    """Horner-like nested evaluation of the Newton form."""
    r = coef[-1]
    for k in range(len(coef) - 2, -1, -1):
        r = r * (x - xs[k]) + coef[k]
    return r


def local_interp(xs, ys, x, k=4, method="newton"):
    """Use only the k nodes nearest to x (avoids Runge oscillation on 44 nodes).
    xs must be sorted ascending with distinct values."""
    idx = sorted(sorted(range(len(xs)), key=lambda i: abs(xs[i] - x))[:k])
    sx, sy = [xs[i] for i in idx], [ys[i] for i in idx]
    if method == "lagrange":
        return lagrange(sx, sy, x)
    return newton_eval(sx, divided_differences(sx, sy), x)