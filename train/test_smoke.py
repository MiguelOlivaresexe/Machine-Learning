"""Prueba de humo: ejecutar el flujo principal y comprobar que el MSE es razonable."""
from train.data_loader import generate_synthetic
from train.model import fit_linear_regression, predict, mse

def smoke_test():
    xs, ys = generate_synthetic(n=20, slope=2.0, intercept=0.5, noise=0.5, seed=1)
    m, b = fit_linear_regression(xs, ys)
    preds = predict(xs, m, b)
    error = mse(ys, preds)
    print(f"Smoke test: slope={m:.3f}, intercept={b:.3f}, mse={error:.4f}")
    # Condición sencilla: el MSE debería ser menor que un umbral razonable para estos datos
    assert error < 4.0, "MSE demasiado alto: posible error en la implementación"

if __name__ == "__main__":
    smoke_test()
