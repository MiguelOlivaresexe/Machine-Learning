"""Generador de datos sintéticos simple.

Devuelve listas de valores x e y con una relación lineal y ruido.
"""
from typing import List, Tuple

def generate_synthetic(n: int = 30, slope: float = 2.5, intercept: float = 1.0, noise: float = 1.0, seed: int = 42) -> Tuple[List[float], List[float]]:
    """Genera n puntos (x,y) con y = slope * x + intercept + ruido.

    Retorna listas de floats.
    """
    import random
    rnd = random.Random(seed)
    xs = [i for i in range(n)]
    ys = [slope * x + intercept + rnd.uniform(-noise, noise) for x in xs]
    return xs, ys

if __name__ == "__main__":
    x, y = generate_synthetic(10)
    print("x:", x)
    print("y:", y)
