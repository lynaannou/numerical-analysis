#### from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Optional, Tuple

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

# ------------------------- Safe parse scope ------------------------- #
_ALLOWED = {
    # constants
    "pi": sp.pi, "e": sp.E, "E": sp.E,
    # basic functions
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "log": sp.log, "ln": sp.log,  # ln alias
    "sqrt": sp.sqrt, "abs": sp.Abs, "sign": sp.sign,
    # piecewise helpers
    "Heaviside": sp.Heaviside, "Piecewise": sp.Piecewise,
}

# ---------------------------- Exceptions --------------------------- #
class DomainError(ValueError):
    """Function value is not finite at a point (nan/inf/complex)."""

class BracketError(ValueError):
    """Bisection precondition broken (no sign change on [a,b])."""

# ----------------------- Internal helpers -------------------------- #
def _parse_expr(expr_str: str, var_name: str = "x") -> tuple[sp.Expr, sp.Symbol]:
    """
    Safely parse an expression string into a SymPy expression of variable `var_name`.
    Supports ^ for power.
    """
    expr_str = expr_str.replace("^", "**")
    x = sp.Symbol(var_name, real=True)
    try:
        expr = sp.sympify(expr_str, locals={**_ALLOWED, var_name: x})
    except Exception as e:
        raise ValueError(f"Cannot parse expression: {e}")
    return expr, x

def compile_function(expr_str: str) -> Callable[[float], float]:
    """
    Compile `expr_str` into a numeric scalar function f: R -> R using NumPy.
    Raises DomainError if evaluation is not finite.
    """
    expr, x = _parse_expr(expr_str, "x")
    f_np = sp.lambdify(x, expr, modules=["numpy"])

    def f_scalar(xval: float) -> float:
        y = f_np(float(xval))
        try:
            y = float(y)
        except Exception:
            raise DomainError(f"f({xval}) is not a finite number.")
        if not isfinite(y):
            raise DomainError(f"f({xval}) is not finite (nan/inf).")
        return y

    return f_scalar

def derivative_at_point(expr_str: str, x0: float, var_name: str = "x") -> tuple[sp.Expr, float]:
    """
    Return (symbolic_derivative, numeric_value) of d/dx(expr_str) at x0.
    """
    expr, x = _parse_expr(expr_str, var_name)
    d_expr = sp.simplify(sp.diff(expr, x))

    # Evaluate exactly first; guard infinities/NaNs
    val = sp.N(d_expr.subs({x: x0}))
    if val.has(sp.zoo, sp.oo, sp.nan, sp.I * sp.oo):
        raise ValueError("Derivative not finite at this point.")

    # Remove tiny imaginary noise
    val = complex(val)
    if abs(val.imag) < 1e-14:
        val = val.real

    return d_expr, float(val)

# --------------------------- Plotting ------------------------------ #
def plot_function(expr_str: str, xmin: float, xmax: float, num: int = 1000, title: Optional[str] = None) -> None:
    """
    Plot y = f(x) on [xmin, xmax]. Ignores non-finite samples.
    """
    if xmin >= xmax:
        raise ValueError("xmin must be < xmax")

    expr, x = _parse_expr(expr_str, "x")
    f_np = sp.lambdify(x, expr, modules=["numpy"])

    xs = np.linspace(xmin, xmax, num)
    ys = f_np(xs)
    ys = np.array(ys, dtype=float)

    mask = np.isfinite(ys)

    plt.figure(figsize=(10, 6))
    plt.plot(xs[mask], ys[mask], label=f"f(x) = {expr_str}")
    plt.axhline(0, linewidth=1)
    plt.axvline(0, linewidth=1)
    plt.grid(True)
    if title:
        plt.title(title)
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.tight_layout()
    plt.show()

# ---------------------- Root-finding methods ----------------------- #
def bisection(
    expr_str: str,
    a: float,
    b: float,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> tuple[float, int, float]:
    """
    Classic bisection (dichotomy). Requires f(a)*f(b) <= 0 and sign change unless one is 0.
    Returns (root_approx, iterations_left, f(root)).
    """
    f = compile_function(expr_str)
    fa = f(a)
    fb = f(b)

    if fa == 0.0:
        return a, max_iter, fa
    if fb == 0.0:
        return b, max_iter, fb
    if fa * fb > 0:
        raise BracketError(
            f"Interval [{a}, {b}] does not bracket a root: f(a)={fa}, f(b)={fb} "
            "(signs must be opposite or one equal to 0)."
        )

    left, right = a, b
    it = max_iter
    while it > 0:
        mid = 0.5 * (left + right)
        fmid = f(mid)
        if abs(fmid) < tol:
            return mid, it, fmid

        fleft = f(left)
        # Decide which half keeps the sign change
        if (fleft < 0 and fmid > 0) or (fleft > 0 and fmid < 0):
            right = mid
        else:
            left = mid

        it -= 1

    root = 0.5 * (left + right)
    return root, it, f(root)

def newton(
    expr_str: str,
    a: float,
    b: float,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> tuple[float, int, float]:
    """
    Newton's method with initial guess at midpoint of [a,b].
    No bracketing requirement; a,b are only used to seed x0=(a+b)/2.
    Returns (root_approx, iterations_left, f(root)).
    """
    f = compile_function(expr_str)
    x = 0.5 * (a + b)
    it = max_iter

    while it > 0:
        fx = f(x)
        if abs(fx) < tol:
            return x, it, fx

        # f'(x)
        _, fprime = derivative_at_point(expr_str, x)
        if fprime == 0:
            raise ValueError(f"Zero derivative encountered at x={x}.")

        x = x - fx / fprime
        it -= 1

    fx = f(x)
    return x, it, fx

def false_position(
    expr_str: str,
    a: float,
    b: float,
    tol: float = 1e-8,
    max_iter: int = 500,
)-> tuple[float, int, float]:
    f = compile_function(expr_str)
    fa = f(a)
    fb = f(b)
    iteration = max_iter
    if fa == 0.0:
        return a, max_iter, fa
    if fb == 0.0:
        return b, max_iter, fb
    if fa * fb > 0:
        raise BracketError(
            f"Interval [{a}, {b}] does not bracket a root: f(a)={fa}, f(b)={fb} "
            "(signs must be opposite or one equal to 0)."
        )
    while (iteration > 0):
        denomin = fb - fa
        nomin = b - a
        c = b - fb * (nomin / denomin)
        fc = f(c)
        if (abs(fc) < tol):
            return c, iteration, fc

        if fa * fc > 0:
            a = c
        else:
            b = c

        iteration -= 1

    c = b - fb * (nomin / denomin)
    return c, iteration, fc

def _tol_floor(t: float, lo: float = 1e-15) -> float:
    # float64 can’t meaningfully go below ~1e-15
    return max(float(t), lo)

def secant(
    expr: str,
    a: float,
    b: float,
    tol: float = 1e-8,
    iteration: int = 100
) -> tuple[float, int, float]:
    """
    Plain Secant method. No bracketing required.
    Returns (root_estimate, iterations_left, f(root)).
    """
    f = compile_function(expr)
    x0, x1 = a, b
    f0, f1 = f(x0), f(x1)

    # exact hits
    if f0 == 0.0:
        return x0, iteration, f0
    if f1 == 0.0:
        return x1, iteration, f1

    tol = _tol_floor(tol)
    it = iteration

    while it > 0:
        denom = (f1 - f0)
        if denom == 0.0:
            raise ValueError("Zero denominator in secant step (f1 == f0).")

        x2 = x1 - f1 * (x1 - x0) / denom
        f2 = f(x2)

        # convergence: by function value or by step size
        if abs(f2) < tol or abs(x2 - x1) < 1e-12:
            return x2, it, f2

        # shift window
        x0, f0 = x1, f1
        x1, f1 = x2, f2
        it -= 1

    # out of iterations: return last estimate
    return x1, it, f1

# ---------------------------- CLI --------------------------------- #
if __name__ == "__main__":
    # --- input function and plot interval ---
    expression = input("Enter a function f(x) (use x as variable): ").strip()
    xmin = float(input("Plot xmin (lower bound): ").strip())
    xmax = float(input("Plot xmax (upper bound): ").strip())

    plot_function(expression, xmin, xmax, title=expression)

    # --- Bisection ---
    print("\n--- Bisection (Dichotomy) ---")
    a = float(input("Bisection: a (must be < b): ").strip())
    b = float(input("Bisection: b (must be > a): ").strip())
    tol = float(input("Tolerance (e.g., 1e-8): ").strip() or "1e-8")
    max_it = int(input("Max iterations (e.g., 100): ").strip() or "100")

    f_tmp = compile_function(expression)
    fa = f_tmp(a)
    fb = f_tmp(b)
    print(f"f(a) = {fa}, f(b) = {fb}, product = {fa*fb}")

    try:
        root, it_left, froot = bisection(expression, a, b, tol=tol, max_iter=max_it)
        print("\n=== Bisection result ===")
        print(f"Approximate root in [{a}, {b}]: x ≈ {root}")
        print(f"f(root) ≈ {froot}")
        print(f"Iterations remaining: {it_left}")
    except (BracketError, DomainError, ValueError) as e:
        print("Bisection error:", e)

    # --- Newton ---
    print("\n--- Newton's Method ---")
    a = float(input("Newton seed interval: a: ").strip())
    b = float(input("Newton seed interval: b: ").strip())
    tol = float(input("Tolerance (e.g., 1e-8): ").strip() or "1e-8")
    max_it = int(input("Max iterations (e.g., 100): ").strip() or "100")

    try:
        root, it_left, froot = newton(expression, a, b, tol=tol, max_iter=max_it)
        print("\n=== Newton result ===")
        print(f"Approximate root (seeded from [{a},{b}]): x ≈ {root}")
        print(f"f(root) ≈ {froot}")
        print(f"Iterations remaining: {it_left}")
    except (DomainError, ValueError) as e:
        print("Newton error:", e)

    # --- False Position ---
    print("\n--- False Position Method ---")
    a = float(input("False Position interval: a: ").strip())
    b = float(input("False Position interval: b: ").strip())
    tol = float(input("Tolerance (e.g., 1e-8): ").strip() or "1e-8")
    max_it = int(input("Max iterations (e.g., 100): ").strip() or "100")

    try:
        root, it_left, froot = false_position(expression, a, b, tol=tol, max_iter=max_it)
        print("\n=== False Position result ===")
        print(f"Approximate root (seeded from [{a},{b}]): x ≈ {root}")
        print(f"f(root) ≈ {froot}")
        print(f"Iterations remaining: {it_left}")
    except (DomainError, ValueError) as e:
        print("False Position Method error:", e)

       # --- Secant ---
    print("\n--- Secant Method ---")
    a = float(input("Secant interval: a: ").strip())
    b = float(input("Secant interval: b: ").strip())
    tol = float(input("Tolerance (e.g., 1e-8): ").strip() or "1e-8")
    max_it = int(input("Max iterations (e.g., 100): ").strip() or "100")

    try:
        root, it_left, froot = secant(expression, a, b, tol=tol, iteration=max_it)
        print("\n=== Secant result ===")
        print(f"Approximate root (seeded from [{a},{b}]): x ≈ {root}")
        print(f"f(root) ≈ {froot}")
        print(f"Iterations remaining: {it_left}")
    except (DomainError, ValueError) as e:
        print("Secant Method error:", e)