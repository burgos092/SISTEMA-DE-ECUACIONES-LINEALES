
# --- Paso 1: Importar las librerías necesarias ---
import numpy as np
from scipy.linalg import lu_factor, lu_solve
import time
import matplotlib.pyplot as plt

# --- Paso 2: Definir el sistema de ecuaciones Ax = b (5x5) ---
A = np.array([
    [2, 1, -1, 3, 2],
    [4, 2, 3, 1, 1],
    [2, 5, -2, 3, 3],
    [4, 4, 6, 2, 2],
    [8, 2, -3, 5, 4]
], dtype=np.float64)

b = np.array([17, 19, 29, 44, 47], dtype=np.float64)

# Diccionario para almacenar los tiempos de ejecución
tiempos = {}
# Número de iteraciones para el benchmark. Esto amplifica el tiempo para poder medirlo.
n_iteraciones = 10000

print("=====================================================================")
print("  SOLUCIÓN DEL TALLER DE SISTEMAS DE ECUACIONES LINEALES 5x5 (V2)")
print(f"       Ejecutando cada método {n_iteraciones} veces para medir rendimiento")
print("=====================================================================\n")

# --- Paso 3: Implementación, verificación y análisis de cada método ---

# --- Método 1: Solucionador Directo de NumPy (np.linalg.solve) ---
start_time_solve = time.time()
for _ in range(n_iteraciones):
    x_solve = np.linalg.solve(A, b)
end_time_solve = time.time()
# Calculamos el tiempo promedio por operación
tiempos['np.linalg.solve'] = (end_time_solve - start_time_solve) / n_iteraciones

print("--- Método 1: Solucionador de NumPy ---")
print(f"Solución x: {x_solve}")
print(f"¿La solución es correcta? {np.allclose(A @ x_solve, b)}")
print(f"Tiempo de ejecución promedio: {tiempos['np.linalg.solve']:.8f} segundos\n")


# --- Método 2: Usando la Matriz Inversa (np.linalg.inv) ---
start_time_inv = time.time()
for _ in range(n_iteraciones):
    A_inv = np.linalg.inv(A)
    x_inv = A_inv @ b
end_time_inv = time.time()
tiempos['Matriz Inversa'] = (end_time_inv - start_time_inv) / n_iteraciones

print("--- Método 2: Matriz Inversa ---")
print(f"Solución x: {x_inv}")
print(f"¿La solución es correcta? {np.allclose(A @ x_inv, b)}")
print(f"Tiempo de ejecución promedio: {tiempos['Matriz Inversa']:.8f} segundos\n")


# --- Método 3: Descomposición LU con SciPy (lu_solve) ---
# Para ser justos en la comparación, incluimos la factorización dentro del bucle.
start_time_lu = time.time()
for _ in range(n_iteraciones):
    lu, piv = lu_factor(A)
    x_lu = lu_solve((lu, piv), b)
end_time_lu = time.time()
tiempos['Descomposición LU'] = (end_time_lu - start_time_lu) / n_iteraciones

print("--- Método 3: Descomposición LU con SciPy ---")
print(f"Solución x: {x_lu}")
print(f"¿La solución es correcta? {np.allclose(A @ x_lu, b)}")
print(f"Tiempo de ejecución promedio: {tiempos['Descomposición LU']:.8f} segundos\n")


# --- Paso 4: Visualización de Resultados y Conclusiones ---
print("--- Generando gráfica de comparación de rendimiento... ---")
metodos = list(tiempos.keys())
tiempos_ejecucion = list(tiempos.values())

plt.figure(figsize=(10, 6))
bars = plt.bar(metodos, tiempos_ejecucion, color=['#5cb3cc', '#c5282f', '#4a4a4a'])
plt.ylabel('Tiempo de ejecución promedio (segundos)')
plt.title(f'Comparación de Rendimiento (Matriz 5x5, Promedio de {n_iteraciones} iteraciones)')
# La escala logarítmica sigue siendo útil
plt.yscale('log')
plt.grid(axis='y', linestyle='--', alpha=0.7)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval, f'{yval:.8f}', va='bottom', ha='center', fontsize=9)

plt.show()