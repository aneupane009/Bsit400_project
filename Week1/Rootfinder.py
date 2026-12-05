"""Root-Finder Module: Bisection and Newton-Raphson."""


def bisection(f, lo, hi, tol=1e-10, max_iter=200):
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        raise ValueError("Root not bracketed: f(lo), f(hi) have same sign")
    for i in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < tol or (hi - lo) / 2 < tol:
            return mid, i
        if flo * fm < 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return mid, max_iter


def newton(f, df, x0, tol=1e-10, max_iter=100):
    x = x0
    for i in range(1, max_iter + 1):
        d = df(x)
        if d == 0:
            raise ZeroDivisionError("zero derivative")
        xn = x - f(x) / d
        if abs(xn - x) < tol:
            return xn, i
        x = xn
    return x, max_iter