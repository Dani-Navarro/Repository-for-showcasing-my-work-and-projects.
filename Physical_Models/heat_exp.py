import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags
from scipy.sparse.linalg import expm

# Parámetros
L = 1  # Longitud del dominio
T = 1  # Tiempo total
n = 50  # Número de puntos en el espacio
alpha = 1  # Coeficiente de difusión
dx = L / (n - 1)  # Tamaño del paso espacial
dt = 0.5*dx**2/alpha  # Paso de tiempo
steps = int(T / dt)  # Número de pasos de tiempo

# Crear la matriz A (Diferencias finitas en segunda derivada)
r = alpha / (dx**2)
diagonals = [r * np.ones(n - 1), -2 * r * np.ones(n), r * np.ones(n - 1)]
A = diags(diagonals, [-1, 0, 1], format='csr')

# Condiciones de contorno en la matriz A
A = A.tolil()  # Convertir a array para modificar las filas
A[0, :] = 0
A[0, 0] = 1  # Primer elemento
A[-1, :] = 0
A[-1, -1] = 1  # Último elemento
A[-1, -2] = -1  # -1 en la penúltima columna
A = A.tocsr()

# Condiciones iniciales: u(x, 0) = 3x * cos(pi * x)
x = np.linspace(0, L, n)
u = 3 * x * np.cos(np.pi * x)

# Precomputar la exponencial de la matriz
E = expm(A * dt)

# Configurar el gráfico
plt.ion()
fig, ax = plt.subplots()
line, = ax.plot(x, u, label="t = 0")
ax.set_xlabel('x')
ax.set_ylabel('u(x, t)')
ax.set_title('Método Exponencial para la Ecuación del Calor')
ax.grid(True)

# Iterar en el tiempo usando la matriz exponencial
for t in range(steps):
    u = E @ u  # Avanzar en el tiempo
    u[0] = 0
    u[-1] = -3 * dx

    # Actualizar el gráfico cada 10 pasos
    if t % 10 == 0:
        line.set_ydata(u)
        ax.set_title(f'Solución de la ecuación del calor, t = {t * dt:.2f}s')
        plt.draw()
        plt.pause(0.01)

plt.ioff()
plt.show()
