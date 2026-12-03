import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Constantes físicas
G = 6.67430e-11  # Constante gravitacional en m^3 kg^-1 s^-2

# Definir las ecuaciones del movimiento
def derivs(t, state, masses):
    x1, y1, z1, x2, y2, z2, x3, y3, z3, vx1, vy1, vz1, vx2, vy2, vz2, vx3, vy3, vz3 = state
    
    # Calcular las distancias entre los cuerpos
    r12 = np.sqrt((x2 - x1)**2 + (y2 - y1)**2 + (z2 - z1)**2)
    r13 = np.sqrt((x3 - x1)**2 + (y3 - y1)**2 + (z3 - z1)**2)
    r23 = np.sqrt((x3 - x2)**2 + (y3 - y2)**2 + (z3 - z2)**2)
    
    # Calcular las aceleraciones
    ax1 = -G * masses[1] * (x1 - x2) / r12**3 - G * masses[2] * (x1 - x3) / r13**3
    ay1 = -G * masses[1] * (y1 - y2) / r12**3 - G * masses[2] * (y1 - y3) / r13**3
    az1 = -G * masses[1] * (z1 - z2) / r12**3 - G * masses[2] * (z1 - z3) / r13**3
    ax2 = -G * masses[0] * (x2 - x1) / r12**3 - G * masses[2] * (x2 - x3) / r23**3
    ay2 = -G * masses[0] * (y2 - y1) / r12**3 - G * masses[2] * (y2 - y3) / r23**3
    az2 = -G * masses[0] * (z2 - z1) / r12**3 - G * masses[2] * (z2 - z3) / r23**3
    ax3 = -G * masses[0] * (x3 - x1) / r13**3 - G * masses[1] * (x3 - x2) / r23**3
    ay3 = -G * masses[0] * (y3 - y1) / r13**3 - G * masses[1] * (y3 - y2) / r23**3
    az3 = -G * masses[0] * (z3 - z1) / r13**3 - G * masses[1] * (z3 - z2) / r23**3
    
    # Derivadas de las posiciones
    dxdt = [vx1, vy1, vz1, vx2, vy2, vz2, vx3, vy3, vz3]
    # Derivadas de las velocidades
    dvxdt = [ax1, ay1, az1, ax2, ay2, az2, ax3, ay3, az3]
    
    return np.concatenate((dxdt, dvxdt))

# 1. Condiciones iniciales para órbitas circulares (Tierra, Luna y satélite)
def circular_orbit_conditions():
    # Condiciones para una órbita circular
    r1 = 0  # Tierra en el origen
    r2 = 384400000  # Distancia Tierra-Luna en metros
    r3 = 600000000  # Distancia entre Tierra y satélite (una órbita más lejana)

    # Velocidades en órbitas circulares
    v1 = 0                            # Velocidad de la tierra  
    v2 = np.sqrt(G * masses[0] / r2)  # Velocidad orbital de la Luna
    v3 = np.sqrt(G * masses[0] / r3)  # Velocidad orbital del satélite

    state = np.array([r1, 0, 0,   # Posición de la Tierra
                      r2, 0, 0,   # Posición de la Luna
                      r3, 0, 0,   # Posición del satélite
                      0, 0, 0,    # Velocidad de la tierra
                      0, v2, 0,   # Velocidad de la Luna
                      0, v3, 0])  # Velocidad del satélite
    return state

# 2. Condiciones iniciales para el punto Lagrangiano L4
def lagrange_L4_conditions():
    r1 = 0  # Tierra en el origen
    r2 = 384400000  # Distancia Tierra-Luna en metros

    # Distancia de los puntos L4 desde los cuerpos principales
    r_L4 = r2  # La distancia es la misma que la distancia Tierra-Luna

    # Ángulo de 60 grados para L4 (en coordenadas polares)
    theta_L4 = np.pi / 3

    state = np.array([r1, 0, 0,   # Posición de la Tierra
                      r2, 0, 0,   # Posición de la Luna
                      r_L4 * np.cos(theta_L4), r_L4 * np.sin(theta_L4), 0,  # Posición L4
                      0, 0, 0,   # Velocidad de la Tierra
                      0, np.sqrt(G * masses[0] / r2), 0,   # Velocidad de la Luna
                      0, np.sqrt(G * masses[0] / r_L4), 0])  # Velocidad del Satélite (L4)
    return state

# Función de condiciones iniciales para el sistema Lagrangiano L5
def lagrange_L5_conditions():
    r1 = 0  # Tierra en el origen
    r2 = 384400000  # Distancia Tierra-Luna en metros

    # Distancia de los puntos L5 desde los cuerpos principales
    r_L5 = r2  # La distancia es la misma que la distancia Tierra-Luna

    # Ángulo de -60 grados para L5 (en coordenadas polares)
    theta_L5 = -np.pi / 3

    state = np.array([r1, 0, 0,   # Posición de la Tierra
                      r2, 0, 0,   # Posición de la Luna
                      r_L5 * np.cos(theta_L5), r_L5 * np.sin(theta_L5), 0,  # Posición L5
                      0, 0, 0,   # Velocidad de la Tierra
                      0, np.sqrt(G * masses[0] / r2), 0,   # Velocidad de la Luna
                      0, np.sqrt(G * masses[0] / r_L5), 0])  # Velocidad del Satélite (L5)
    return state

# Masas de los cuerpos
masses = [5.972e24, 7.348e22, 1e5]  # En kg (Tierra, Luna, satélite)

# Tiempo de simulación (1 año)
t = np.linspace(0, 365*24*3600, 20000)  # Un año en segundos

# Elegir cuál conjunto de condiciones iniciales usar
# Condiciones para órbitas circulares:
state_circular = circular_orbit_conditions()

# Condiciones para el punto Lagrangiano L4:
state_L4 = lagrange_L4_conditions()

# Condiciones para el punto Lagrangiano L4:
state_L5 = lagrange_L5_conditions()

# Resolver las ecuaciones diferenciales para la trayectoria base usando RK45
solution_base = solve_ivp(derivs, (t[0], t[-1]), state_L4, args=(masses,), t_eval=t, method='RK45')

# Perturbar ligeramente la trayectoria base (crear una trayectoria perturbada)
state_perturbed = state_L4.copy()
state_perturbed[6] += 1e3  # Perturbación en la posición del Satélite en x
state_perturbed[7] += 1e3  # Perturbación en la posición del Satélite en x
state_perturbed[8] += 1e3  # Perturbación en la posición del Satélite en x

# Resolver las ecuaciones diferenciales para la trayectoria perturbada usando RK45
solution_perturbed = solve_ivp(derivs, (t[0], t[-1]), state_perturbed, args=(masses,), t_eval=t, method='RK45')

# Calcular la distancia entre las trayectorias base y perturbada
# distances = np.sqrt((solution_base.y[6] - solution_perturbed.y[6])**2 +
#                     (solution_base.y[7] - solution_perturbed.y[7])**2 +
#                     (solution_base.y[8] - solution_perturbed.y[8])**2)

# # Calcular el logaritmo de la distancia
# log_distances = np.log(distances / distances[0])

# # Suavizar la diferencia logarítmica
# log_distances_smooth = np.convolve(log_distances, np.ones(100)/100, mode='valid')  # Suavizado simple

# # Calcular el exponente de Lyapunov como la pendiente de la curva suavizada
# lyapunov = np.gradient(log_distances_smooth, t[:len(log_distances_smooth)])  # Usamos el tiempo correspondiente
#lyapunov = np.gradient(log_distances, t)

# Calcular la distancia entre las trayectorias base y perturbada
distances = np.sqrt((solution_base.y[6] - solution_perturbed.y[6])**2 +
                    (solution_base.y[7] - solution_perturbed.y[7])**2 +
                    (solution_base.y[8] - solution_perturbed.y[8])**2)

# Calcular el logaritmo de la distancia
log_distances = np.log(distances / distances[0])

# # Usar un promedio móvil para suavizar las fluctuaciones pequeñas
# log_distances_smooth = np.convolve(log_distances, np.ones(100)/100, mode='valid')

# # Calcular el exponente de Lyapunov como la tasa de crecimiento
# lyapunov = np.gradient(log_distances_smooth, t[:len(log_distances_smooth)])  # Derivada temporal

# # Calcular un promedio del exponente de Lyapunov a lo largo del tiempo
# lyapunov_avg = np.mean(lyapunov)

# # Mostrar el valor promedio
# print(f'Exponente de Lyapunov promedio: {lyapunov_avg}')



# # Graficar las trayectorias
# plt.figure(figsize=(10, 8))
# plt.plot(solution_base.y[6], solution_base.y[7], label='Trayectoria base (Satélite)')
# plt.plot(solution_perturbed.y[6], solution_perturbed.y[7], label='Trayectoria perturbada (Satélite)')
# plt.xlabel('Posición X (m)')
# plt.ylabel('Posición Y (m)')
# plt.title('Trayectorias de las trayectorias base y perturbada')
# plt.legend()
# plt.grid(True)
# plt.axis('equal')
# plt.show()

# # Graficar el exponente de Lyapunov
# plt.figure(figsize=(10, 8))
# plt.plot(t[:len(lyapunov)], lyapunov, label="Exponente de Lyapunov")
# plt.xlabel('Tiempo [s]')
# plt.ylabel('Exponente de Lyapunov')
# plt.title('Crecimiento Exponencial de la Divergencia de Trayectorias')
# plt.legend()
# plt.grid(True)
# plt.show()

# Asumimos que `solution_base` y `solution_perturbed` son los resultados de la integración
# solution_base.y tiene las trayectorias de los cuerpos (posiciones X, Y, Z) para el sistema base

# Extraer las posiciones de las trayectorias de los tres cuerpos
# x_base = solution_base.y[6]
# y_base = solution_base.y[7]
# z_base = solution_base.y[8]

# # Extraer las posiciones de las trayectorias de los tres cuerpos en el sistema perturbado
# x_perturbed = solution_perturbed.y[6]
# y_perturbed = solution_perturbed.y[7]
# z_perturbed = solution_perturbed.y[8]

# # Aplicar la Transformada Rápida de Fourier (FFT) a las trayectorias de cada cuerpo
# # Podemos hacerlo para cada componente de la posición (X, Y, Z) por separado
# fft_x_base = np.fft.fft(x_base)
# fft_y_base = np.fft.fft(y_base)
# fft_z_base = np.fft.fft(z_base)

# fft_x_perturbed = np.fft.fft(x_perturbed)
# fft_y_perturbed = np.fft.fft(y_perturbed)
# fft_z_perturbed = np.fft.fft(z_perturbed)

# # Frecuencias correspondientes
# frequencies = np.fft.fftfreq(len(x_base), d=(t[1] - t[0]))  # t es el tiempo de integración

# # Graficar los espectros de frecuencia para las trayectorias base
# plt.figure(figsize=(12, 8))
# plt.subplot(3, 1, 1)
# plt.plot(frequencies[:len(frequencies)//2], np.abs(fft_x_base)[:len(frequencies)//2], label="X (Base)")
# plt.title("Espectro de Frecuencia (X - Base)")
# plt.xlabel("Frecuencia [Hz]")
# plt.ylabel("Amplitud")
# plt.grid(True)

# plt.subplot(3, 1, 2)
# plt.plot(frequencies[:len(frequencies)//2], np.abs(fft_y_base)[:len(frequencies)//2], label="Y (Base)")
# plt.title("Espectro de Frecuencia (Y - Base)")
# plt.xlabel("Frecuencia [Hz]")
# plt.ylabel("Amplitud")
# plt.grid(True)

# plt.subplot(3, 1, 3)
# plt.plot(frequencies[:len(frequencies)//2], np.abs(fft_z_base)[:len(frequencies)//2], label="Z (Base)")
# plt.title("Espectro de Frecuencia (Z - Base)")
# plt.xlabel("Frecuencia [Hz]")
# plt.ylabel("Amplitud")
# plt.grid(True)

# plt.tight_layout()
# plt.show()

# # Graficar los espectros de frecuencia para las trayectorias perturbadas
# plt.figure(figsize=(12, 8))
# plt.subplot(3, 1, 1)
# plt.plot(frequencies[:len(frequencies)//2], np.abs(fft_x_perturbed)[:len(frequencies)//2], label="X (Perturbada)")
# plt.title("Espectro de Frecuencia (X - Perturbada)")
# plt.xlabel("Frecuencia [Hz]")
# plt.ylabel("Amplitud")
# plt.grid(True)

# plt.subplot(3, 1, 2)
# plt.plot(frequencies[:len(frequencies)//2], np.abs(fft_y_perturbed)[:len(frequencies)//2], label="Y (Perturbada)")
# plt.title("Espectro de Frecuencia (Y - Perturbada)")
# plt.xlabel("Frecuencia [Hz]")
# plt.ylabel("Amplitud")
# plt.grid(True)

# plt.subplot(3, 1, 3)
# plt.plot(frequencies[:len(frequencies)//2], np.abs(fft_z_perturbed)[:len(frequencies)//2], label="Z (Perturbada)")
# plt.title("Espectro de Frecuencia (Z - Perturbada)")
# plt.xlabel("Frecuencia [Hz]")
# plt.ylabel("Amplitud")
# plt.grid(True)

# plt.tight_layout()
# plt.show()


# Calcular el exponente de Lyapunov como la pendiente de la curva logarítmica
# Si se observa un crecimiento exponencial, la pendiente debería ser constante
lyapunov = np.gradient(log_distances, t)  # Esto calcula la derivada de la distancia logarítmica con respecto al tiempo

# Graficar las trayectorias
plt.figure(figsize=(10, 8))
plt.plot(solution_base[:, 6], solution_base[:, 7], label='Trayectoria base (Satélite)')
plt.plot(solution_perturbed[:, 6], solution_perturbed[:, 7], label='Trayectoria perturbada (Satélite)')
plt.xlabel('Posición X (m)')
plt.ylabel('Posición Y (m)')
plt.title('Trayectorias de las trayectorias base y perturbada')
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.show()

# Graficar el exponente de Lyapunov
plt.figure(figsize=(10, 8))
plt.plot(t, lyapunov, label="Exponente de Lyapunov")
plt.xlabel('Tiempo [s]')
plt.ylabel('Exponente de Lyapunov')
plt.title('Crecimiento Exponencial de la Divergencia de Trayectorias')
plt.legend()
plt.grid(True)
plt.show()