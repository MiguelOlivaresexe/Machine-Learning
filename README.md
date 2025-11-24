`train/run_lab.py` - Script principal que demuestra comandos y ejecuta el flujo.

- `train/data_loader.py` - Genera datos sintéticos.
- `train/model.py` - Implementa una regresión lineal simple (closed-form).
- `train/test_smoke.py` - Prueba de humo para validar que el script corre.
- `requirements.txt` - Dependencias (vacío por defecto).

Cómo ejecutar (PowerShell en Windows):

```powershell
python "c:\Users\Angel\Desktop\ML\train\run_lab.py"
```

Notas:

- El ejemplo evita importar `numpy`/`sklearn` para que funcione aun si existe un `numpy.py` en el proyecto.
# Machine-Learning
