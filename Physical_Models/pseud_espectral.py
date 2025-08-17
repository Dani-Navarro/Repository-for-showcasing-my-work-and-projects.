import numpy as np
import matplotlib.pyplot as plt
import time

# Parámetros
L = 1         # Longitud del dominio [0, 1]
N = 2**7      # Número de puntos espaciales
dx = L/N
dt = 0.00001  # Paso temporal
T = 1         # Tiempo final
nu = 0.05     # Coeficiente de viscosidad

# Condiciones iniciales
x = np.linspace(0, L, N, endpoint=False)
u_finitas = 1 + 0.5 * np.sin(2 * np.pi * x)
u_spectral = u_finitas.copy()


# Números de onda
k = 2 * np.pi * np.fft.fftfreq(N, dx)  # Números de onda
k = 1j * k

def upwind_flux(u):
    flux = np.zeros_like(u)
    for i in range(1, len(u) - 1):
        if u[i] >= 0 and u[i + 1] >= 0:
            flux[i] = 0.5 * u[i]**2
        elif u[i] < 0 and u[i + 1] < 0:
            flux[i] = 0.5 * u[i + 1]**2
        elif u[i] > 0 and u[i+1] < 0:  # Cuando u[i] es positivo y u[i + 1] es negativo
            if u[i] > np.abs(u[i+1]):
                flux[i] = 0.5 * u[i]**2  # Usar u[i]
            else:
                flux[i] = 0.5 * u[i+1]**2 #Usamos u[i+1]
    return flux


# Inicialización de la gráfica interactiva
plt.ion()
fig, ax = plt.subplots()
line_finitas, = ax.plot(x, u_finitas, label='Diferencias Finitas', linestyle='dashed')
line_spectral, = ax.plot(x, u_spectral, label='Pseudo-espectral', linestyle='solid')
ax.set_xlabel('x')
ax.set_ylabel('u')
ax.set_title('Comparación: Diferencias Finitas vs Pseudo-espectral')
ax.legend()

update_interval = int(0.01 / dt)  # Actualizar cada 0.01 segundos
# Método de diferencias finitas
start_time = time.time()
time_finitas = 0
while time_finitas < T:
    # Término viscoso con índices periódicos
    uxx = (np.roll(u_finitas, -1) - 2 * u_finitas + np.roll(u_finitas, 1)) / dx**2
    
    # Flujo convectivo calculado con upwind
    flux_convective = upwind_flux(u_finitas)
    convective_term = (flux_convective - np.roll(flux_convective, 1)) / dx

    # Actualización explícita
    u_finitas -= dt * (convective_term - nu * uxx)
    
    # Avance temporal
    time_finitas += dt


    # Actualizar la gráfica en cada paso

    if int(time_finitas / dt) % update_interval == 0:
        line_finitas.set_ydata(u_finitas)
        #line_spectral.set_ydata(u_spectral)
        plt.draw()
        plt.pause(0.01)

time_finitas_elapsed = time.time() - start_time

# Método pseudo-espectral
start_time = time.time()
time_spectral = 0

while time_spectral < T:
    u_hat = np.fft.fft(u_spectral)#Vamos al espacio espectral
    du_dx_hat = k * u_hat  # Derivada
    du_dx = np.fft.ifft(du_dx_hat).real#Volvemos al espacio de partida
    
    nonlinear_term = u_spectral * du_dx#Calculamos el término no lineal
    
    second = k**2*u_hat#Calculo la segunda derivada en el espacio espectral
    second_back = np.fft.ifft(second).real #Volvemos al espacio de partida
    
    u_spectral = u_spectral + dt*(- nonlinear_term + nu*second_back)#Calculamos con todo calculado en el espacio de partida
    time_spectral += dt

    # Actualización interactiva
    if int(time_spectral / dt) % update_interval == 0:#Actualizamos unos pocos plot para ir deprisa
        line_spectral.set_ydata(u_spectral)
        plt.draw()
        plt.pause(0.01)

time_spectral_elapsed = time.time() - start_time

# Mostrar tiempos de ejecución
print(f"Tiempo de diferencias finitas: {time_finitas_elapsed:.4f} segundos")
print(f"Tiempo de pseudo-espectral: {time_spectral_elapsed:.4f} segundos")

# Desactivar la actualización interactiva
plt.ioff()
plt.show()