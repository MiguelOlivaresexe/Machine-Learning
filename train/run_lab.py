"""Script principal del laboratorio de pruebas.

Demuestra comandos básicos de Python y usa el modelo simple para ajustar datos sintéticos.
"""
from train.data_loader import generate_synthetic
from train.model import fit_linear_regression, predict, mse

def demo_basic_python_commands():
    print("--- Demostración: comandos básicos de Python ---")
    # Variables y operaciones
    a = 10
    b = 3
    print(f"a={a}, b={b}, a+b={a+b}, a/b={a/b:.3f}")

    # Listas y comprensión
    lista = [i*i for i in range(6)]
    print("lista (lista por comprensión):", lista)

    # Funciones y bucles
    def saludo(nombre):
        return f"Hola, {nombre}!"

    for nombre in ["Ana", "Luis"]:
        print(saludo(nombre))

def run_example():
    print("\n--- Generando datos sintéticos ---")
    xs, ys = generate_synthetic(n=30, slope=2.5, intercept=1.0, noise=1.0, seed=123)
    print(f"Primeros 5 x: {xs[:5]}")
    print(f"Primeros 5 y: {ys[:5]}")

    print("\n--- Ajustando modelo (regresión lineal simple) ---")
    m, b = fit_linear_regression(xs, ys)
    print(f"Parámetros ajustados: slope={m:.4f}, intercept={b:.4f}")

    preds = predict(xs, m, b)
    error = mse(ys, preds)
    print(f"MSE en datos de entrenamiento: {error:.4f}")

    # Mostrar algunas predicciones
    for xi, yi, pi in zip(xs[:5], ys[:5], preds[:5]):
        print(f"x={xi}  y_true={yi:.3f}  y_pred={pi:.3f}")

def main():
    print("Iniciando laboratorio de pruebas (ejemplo ML básico)\n")
    demo_basic_python_commands()
    run_example()

if __name__ == "__main__":
    main()
