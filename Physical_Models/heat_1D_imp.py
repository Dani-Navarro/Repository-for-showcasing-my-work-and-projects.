import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

# Parámetros
L = 9  # Longitud del dominio
T = 2  # Tiempo total
n = 100  # Número de puntos en el espacio
alpha = 1  # Coeficiente de difusión, si es alto acaba en 0 rápidamente
dx = L / (n - 1)  # Tamaño del paso espacial
dt = 0.5*dx**2/alpha  # Paso de tiempo
steps = int(T / dt)  # Número de pasos de tiempo

# Condiciones iniciales: u(x, 0) = 3x * cos(pi * x)
x = np.linspace(0, L, n)
u = 3 * x * np.cos(np.pi * x)

# Crear la matriz del sistema implícito A * u^{n+1} = u^n
r = alpha * dt / (dx**2)
diagonals = [[-r] * (n - 1), [1 + 2*r] * n, [-r] * (n - 1)]
A = diags(diagonals, [-1, 0, 1], format='csr')#Es la matriz (I-rA)

# Condiciones de contorno en la matriz A
A = A.tolil()  # Convertir a array para modificar las filas
A[0, :] = 0
A[0, 0] = 1  # Primer elemento
A[-1, :] = 0
A[-1, -1] = 1  # Último elemento
A[-1, -2] = -1  # -1 en la penúltima columna
A = A.tocsr()

# Configurar el gráfico
plt.ion()  # Modo interactivo
fig, ax = plt.subplots()
line, = ax.plot(x, u, label="t = 0")
ax.set_xlabel('x')
ax.set_ylabel('u(x, t)')
ax.set_title('Solución de la ecuación del calor (método implícito)')
ax.grid(True)

# Iterar en el tiempo y graficar cada paso
for t in range(steps):
    # Vector del lado derecho: u^n
    b = u.copy()
    b[0] = 0  # Condición de contorno en x=0
    b[-1] = -3 * dx # Condición de contorno en x=L
    
    # Resolver el sistema A * u^{n+1} = u^n
    u = spsolve(A, b)

    # Actualizar el gráfico
    if t % 10 == 0:  # Actualizar el gráfico cada 100 pasos
        line.set_ydata(u)
        ax.set_title(f'Solución de la ecuación del calor, t = {t * dt:.2f}s')
        plt.draw()
        plt.pause(0.01)

plt.ioff()  # Desactivar modo interactivo
plt.show()
