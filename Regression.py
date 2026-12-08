"""Regression Engine (Week 6): multivariate least squares.

Trains a model D = X * beta by minimising E(beta) = sum_i (D_i - yhat_i)^2.
Setting dE/dbeta = 0 gives the normal equations (X^T X) beta = X^T D, which are
solved with OUR Gauss-Jordan / LU solvers (no numpy in the algorithm itself).
"""
from Week1.Datainput import augment
from Week1.Linearsolver import gauss_jordan, lu_solve


def transpose(M):
    return [list(r) for r in zip(*M)]


def matmul(A, B):
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def matvec(A, v):
    return [sum(a * b for a, b in zip(row, v)) for row in A]


class RegressionEngine:
    def __init__(self, solver="gj"):
        self.solver = gauss_jordan if solver == "gj" else lu_solve
        self.beta = None

    def fit(self, X, y):
        Xt = transpose(X)
        N = matmul(Xt, X)                      # X^T X
        r = matvec(Xt, y)                      # X^T y
        self.beta = self.solver(augment(N, r)) # solve [N | r]
        return self.beta

    def predict(self, X):
        return matvec(X, self.beta)

    @staticmethod
    def sse(y, yhat):
        """E = sum of squared residuals."""
        return sum((a - b) ** 2 for a, b in zip(y, yhat))

    def residuals(self, X, y):
        return [a - b for a, b in zip(y, self.predict(X))]

    def gradient_descent(self, X, y, lr=0.05, iters=20000):
        """Independent check: iterate beta <- beta - lr * dE/dbeta (use standardised X)."""
        m, n = len(X), len(X[0])
        b = [0.0] * n
        for _ in range(iters):
            res = [yi - p for yi, p in zip(y, matvec(X, b))]
            g = [-2 * sum(X[i][j] * res[i] for i in range(m)) / m for j in range(n)]
            b = [bj - lr * gj for bj, gj in zip(b, g)]
        return b