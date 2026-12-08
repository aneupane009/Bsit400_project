"""Linear Solver Module: Gauss-Jordan (partial pivoting) and LU (Doolittle)."""


def gauss_jordan(aug):
    """Solve [A|b] in place on a copy. Pseudocode:
       FOR col: pivot = row with max |a[row][col]|; swap; normalise pivot row;
                eliminate col in ALL other rows. Solution = last column."""
    M = [r[:] for r in aug]
    n = len(M)
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-14:
            raise ValueError("Singular / ill-conditioned matrix")
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        M[c] = [v / piv for v in M[c]]
        for r in range(n):
            if r != c:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def lu_solve(aug):
    """Doolittle LU with partial pivoting, then forward/back substitution."""
    n = len(aug)
    A = [r[:n] for r in aug]
    b = [r[n] for r in aug]
    perm = list(range(n))
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(A[r][k]))
        A[k], A[p] = A[p], A[k]
        perm[k], perm[p] = perm[p], perm[k]
        b[k], b[p] = b[p], b[k]
        for i in range(k + 1, n):
            A[i][k] /= A[k][k]
            for j in range(k + 1, n):
                A[i][j] -= A[i][k] * A[k][j]
    y = [0.0] * n
    for i in range(n):
        y[i] = b[i] - sum(A[i][j] * y[j] for j in range(i))
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - sum(A[i][j] * x[j] for j in range(i + 1, n))) / A[i][i]
    return x