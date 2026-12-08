"""Validation Module (Week 7): goodness of fit and error propagation."""
import math
from Week1.Linearsolver import gauss_jordan
from Regression import RegressionEngine, matmul, transpose


def r_squared(y, yhat):
    ybar = sum(y) / len(y)
    sst = sum((v - ybar) ** 2 for v in y)
    return 1 - sum((a - b) ** 2 for a, b in zip(y, yhat)) / sst


def adj_r_squared(r2, m, k):
    """k = number of parameters including intercept."""
    return 1 - (1 - r2) * (m - 1) / (m - k)


def aic(y, yhat, k):
    m = len(y)
    return m * math.log(sum((a - b) ** 2 for a, b in zip(y, yhat)) / m) + 2 * k


def rmse(y, yhat):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, yhat)) / len(y))


def loo_cv_rmse(X, y):
    """Refit m times, each time predicting the held-out row."""
    errs = []
    for i in range(len(y)):
        Xi, yi = X[:i] + X[i + 1:], y[:i] + y[i + 1:]
        e = RegressionEngine(); e.fit(Xi, yi)
        errs.append(e.predict([X[i]])[0] - y[i])
    return math.sqrt(sum(v * v for v in errs) / len(errs))


def inverse(M):
    """Inverse via Gauss-Jordan: solve M x = e_j for each unit vector."""
    n = len(M)
    cols = [gauss_jordan([M[i][:] + [1.0 if i == j else 0.0] for i in range(n)]) for j in range(n)]
    return transpose(cols)


def coef_std_errors(X, y, beta):
    """sigma^2 = E/(m-k);  Cov(beta) = sigma^2 (X^T X)^-1."""
    m, k = len(X), len(X[0])
    pred = [sum(a * b for a, b in zip(r, beta)) for r in X]
    s2 = sum((a - b) ** 2 for a, b in zip(y, pred)) / (m - k)
    inv = inverse(matmul(transpose(X), X))
    return [math.sqrt(s2 * inv[i][i]) for i in range(k)], s2, inv


def propagate_inputs(beta, P, G, sP, sG):
    """First-order: sigma_D^2 = (b1 sP)^2 + (b2 sG)^2 (linear model A). Returns terms."""
    tP, tG = beta[1] * sP, beta[2] * sG
    return tP, tG, math.sqrt(tP ** 2 + tG ** 2)