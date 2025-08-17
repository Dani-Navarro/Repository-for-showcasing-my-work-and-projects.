import numpy as np
import matplotlib.pyplot as plt

# Parámetros
L = 1  # Longitud del dominio
T = 1  # Tiempo total
n = 100  # Número de puntos en el espacio
alpha = 1  # Coeficiente de difusión
dx = L / (n - 1)  # Tamaño del paso espacial
dt = 0.5*dx**2/alpha  # Paso de tiempo
steps = int(T / dt)  # Número de pasos de tiempo

# Condiciones iniciales: u(x, 0) = 3x * cos(pi * x)
x = np.linspace(0, L, n)
u = 3 * x * np.cos(np.pi * x)#Aquí ya se evalua todo el tiempo 0
#u = 0.5*np.sin(np.pi*x) #Otra función de prueba
u_new = u.copy()  # Vector para la nueva iteración

# Coeficiente de estabilidad
r = alpha * dt / dx**2
if r > 0.5:# Al cambiar el dt esto realmente no es necesario, pero lo he dejado para pruebas.
    raise ValueError(f"El método no es estable para r = {r:.2f}. Reduce dt o incrementa n.")

# Configurar el gráfico
plt.ion()  # Modo interactivo
fig, ax = plt.subplots()
line, = ax.plot(x, u, label="t = 0")
ax.set_xlabel('x')
ax.set_ylabel('u(x, t)')
ax.set_title('Solución de la ecuación del calor')
ax.grid(True)

# Iterar en el tiempo y graficar cada paso
for t in range(steps):#Empieza con el tiempo 1, ya que el 0 está contenido de antes
    # Actualización explícita de cada punto interior( espacial)
    for i in range(1, n - 1):
        u_new[i] = u[i] + r * (u[i+1] - 2 * u[i] + u[i-1])
    
    # Condiciones de contorno
    u_new[0] = 0
    u_new[-1] = -3*dx
    
    # Actualizar la solución
    u[:] = u_new

    # Actualizar el gráfico
    if t % 100 == 0:  # Actualizar el gráfico cada 100 pasos
        line.set_ydata(u)
        ax.set_title(f'Solución de la ecuación del calor, t = {t * dt:.2f}s')
        plt.draw()
        plt.pause(0.01)  # Pausar para permitir la actualización gráfica

plt.ioff()  # Desactivar modo interactivo
plt.show()
