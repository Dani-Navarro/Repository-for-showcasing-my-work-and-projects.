from scipy.sparse import dia_matrix
import numpy as np
import scipy as sc
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt 
from mpl_toolkits.mplot3d import Axes3D
from scipy.linalg import solve

# Tamaño de la matriz
n = 11
N = n**2

# Creo las diagonales
A = -4 * np.ones(n)
B = np.ones(n-1)
C = np.ones(n-1)

# Creamos la matriz tridiagonal M
M = sc.sparse.diags([A, B, C], [0, 1, -1], format='lil')

# Cambiar filas de la matriz para condiciones de contorno
M[0] = np.zeros(n)
M[0, 0] = 1
M[-1] = np.zeros(n)
M[-1, n-1] = 1
M[-1, n-2] = -1

# Se convierte a formato CSR
M_opt = M.tocsr()

# Crear las matrices identidad dispersas
I_dis = sc.sparse.eye(n, format='csr')
I_dis_under = sc.sparse.diags(B, -1, shape=(n, n), format='csr')
I_dis_over = sc.sparse.diags(B, 1, shape=(n, n), format='csr')

# Convertir a formato lil para modificar los elementos
I_dis = I_dis.tolil()

# Establecer los primeros y últimos 1 en 0
I_dis[0, 0] = 0  # Primer elemento
I_dis[n-1, n-1] = 0  # Último elemento

# Convertir de nuevo a formato csr 
I_dis_csr = I_dis.tocsr()

# Multiplicación tensorial (Kronecker product)
M_grande = sc.sparse.kron(I_dis, M_opt, format='csr')
I_under_grande = sc.sparse.kron(I_dis_under, I_dis, format='csr')
I_over_grande = sc.sparse.kron(I_dis_over, I_dis, format='csr')

# Sumamos las tres matrices para obtener la matriz final
M_final = M_grande + I_under_grande + I_over_grande

# Convertir a formato lil para modificar bloques
M_lil = M_final.tolil()

# Modificar el primer bloque para que sea una matriz identidad
for i in range(n):
    M_lil[i, :] = 0  # Poner toda la fila en ceros
    M_lil[i, i] = 1  # Poner 1 en la diagonal principal (Matriz identidad)

# Modificar el último bloque:
# Hacemos que sea la identidad negativa en el último bloque, junto con otra identidad
for i in range(N - n, N):  # Últimas n filas
    M_lil[i, :] = 0  # Poner toda la fila en ceros
    M_lil[i, i] = 1   # Otra identidad al lado de la negativa
    M_lil[i, i - n] = -1  # Identidad negativa

# Convertimos de nuevo a CSR para usarla en cálculos
M_modif = M_lil.tocsr()


# Definimos las condiciones iniciales
x_0 = 0
x_1 = 1/2
y_0 = x_0
y_1 = x_1

#Frontera en x=1/2
def b_xf(y):
    return (1/4)*np.sin(np.pi*y)

# Función en el interior
def base(x, y):
    return 2*np.sin(np.pi*y) - x**2*np.pi**2*np.sin(np.pi*y)

# Condición en y
def y_f(x):
    return x**2  

# Crear el vector b
b_final = np.zeros(N)

for i in range(n):
    for j in range(n):
        idx = i * n + j
        x = x_0 + i * (x_1 - x_0) / (n-1)
        y = y_0 + j * (y_1 - y_0) / (n-1)
        
        if i == 0:  # Frontera en x=0
            b_final[idx] = 0
        elif i == n-1:  # Frontera en x=1/2
            b_final[idx] = b_xf(y)
        elif j == 0 and i != n-1 and i != 0:  # Frontera en y=0 o y=1/2
            b_final[idx] = 0
        elif j == n-1 and i != n-1 and i != 0:
            b_final[idx] = y_f(x)
        else:  # Interior
            b_final[idx] = base(x, y)

# Solución del sistema M_modif * x = b
x_sol = - spsolve(M_modif, b_final)


# Graficar la solución en 3D
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

X, Y = np.meshgrid(np.linspace(x_0, x_1, n), np.linspace(y_0, y_1, n))
Z = x_sol.reshape((n, n))

# Crear gráfico de superficie
ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor='k')


# Guardar la figura
plt.savefig('Poisson3D_11.png')
plt.close()
