"""Modelo simple: regresión lineal por fórmula cerrada (mínimos cuadrados).

Funciones:
- fit_linear_regression(x, y) -> (slope, intercept)
- predict(x, slope, intercept) -> list[y_pred]
- mse(y_true, y_pred)
"""
from typing import List, Tuple

def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0

def fit_linear_regression(x: List[float], y: List[float]) -> Tuple[float, float]:
    """Ajusta una recta y = m*x + b mediante fórmula cerrada.

    Devuelve (m, b).
    """
    if not x or not y or len(x) != len(y):
        raise ValueError("x e y deben ser listas no vacías de igual longitud")

    mx = mean(x)
    my = mean(y)

    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    den = sum((xi - mx) ** 2 for xi in x)
    if den == 0:
        m = 0.0
    else:
        m = num / den

    b = my - m * mx
    return m, b

def predict(x: List[float], slope: float, intercept: float) -> List[float]:
    return [slope * xi + intercept for xi in x]

def mse(y_true: List[float], y_pred: List[float]) -> float:
    if not y_true:
        return 0.0
    n = len(y_true)
    return sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / n

if __name__ == "__main__":
    # breve demostración
    xs = [0,1,2,3,4]
    ys = [1.0, 3.6, 6.9, 9.1, 11.8]
    m,b = fit_linear_regression(xs, ys)
    print(f"m={m:.3f}, b={b:.3f}")
    preds = predict(xs, m, b)
    print("preds:", preds)
    print("mse:", mse(ys, preds))
