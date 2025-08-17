import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Parámetros del problema
L = 2.0          # Longitud del dominio
Nx = 500         # Número de puntos espaciales
dx = L / Nx      # Paso espacial
dt = 0.0001       # Paso temporal
T = 2.0          # Tiempo final

# Condiciones iniciales
x = np.linspace(0, L, Nx, endpoint=False)
u = np.sin(2 * np.pi * x) #Elegimos una función periódica, que cumple con el upwind creado

# Función para calcular el flujo convectivo usando el método upwind
def upwind_flux(u):
    flux = np.zeros_like(u)
    for i in range(1, len(u) - 1):
        if u[i] >= 0 and u[i + 1] >= 0:
            flux[i] = 0.5 * u[i]**2  # Usar u[i]
        elif u[i] < 0 and u[i + 1] < 0:
            flux[i] = 0.5 * u[i + 1]**2  # Usar u[i + 1]
        elif u[i] > 0 and u[i+1] < 0:  # Cuando u[i] es positivo y u[i + 1] es negativo
            if u[i] > np.abs(u[i+1]):
                flux[i] = 0.5 * u[i]**2  # Usar u[i]
            else:
                flux[i] = 0.5 * u[i+1]**2 #Usamos u[i+1]
    return flux


# Bucle en el tiempo
time = 0
while time < T:
    # Cálculo del término convectivo
    flux_convective = upwind_flux(u)
    
    # Paso temporal (esquema explícito)
    u[1:-1] -= dt * (flux_convective[1:-1] - flux_convective[:-2]) / dx  # Se ajusta el índice
    
    # Condiciones de contorno periódicas
    u[-1] = u[1]
    u[0] = u[-2]
    
    # Actualización del tiempo
    time += dt

# Resultados
plt.plot(x, u, label='Solución en t={:.2f}'.format(T))
plt.xlabel('x')
plt.ylabel('u')
plt.title('Ecuación de Burgers sin Viscosidad')
plt.legend()
plt.show()



