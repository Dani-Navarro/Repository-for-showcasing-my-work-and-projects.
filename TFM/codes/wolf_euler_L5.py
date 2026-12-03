import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# Constantes
G = 6.67430e-11  # Constante de gravitación universal en m^3/kg/s^2
Ms = 1.989e30  # Masa del Sol en kg
Mt = 5.972e24  # Masa de la Tierra en kg
Ml = 7.348e22  # Masa de la Luna en kg
R_te = 1.496e11  # Distancia Tierra-Sol en metros
R_tl = 3.844e8  # Distancia Tierra-Luna en metros

# Posición y velocidades para la configuración circular de Euler
# Los tres cuerpos están en un triángulo equilátero con el Sol en el origen
# Se colocan a una distancia de R_te entre la Tierra y la Luna, con un ángulo de 120 grados
theta = np.pi / 3  # 120 grados

x_t = R_te * np.cos(0)  # Tierra
y_t = R_te * np.sin(0)

x_l = R_te * np.cos(theta)  # Luna
y_l = R_te * np.sin(theta)

# El Sol está en el origen
x_s = 0.0
y_s = 0.0

# Condiciones iniciales: Sol en el origen, Tierra y Luna en posiciones con un triángulo equilátero
initial_conditions_euler = [
    x_s, y_s,  # Sol
    x_t, y_t,  # Tierra
    x_l, y_l,  # Luna
    0.0, 29780.0,  # Velocidad de la Tierra (aproximadamente 29.78 km/s)
    0.0, 29780.0  # Velocidad de la Luna (aproximadamente 29.78 km/s)
]

# Condiciones iniciales para el punto L5
# L5 está a 60 grados detrás de la Tierra, en un triángulo equilátero
theta_L5 = -np.pi / 3  # -60 grados respecto a la Tierra

x_L5 = R_te * np.cos(theta_L5)  # L5
y_L5 = R_te * np.sin(theta_L5)

initial_conditions_L5 = [
    x_s, y_s,  # Sol
    x_t, y_t,  # Tierra
    x_L5, y_L5,  # L5 (Luna en L5)
    0.0, 29780.0,  # Velocidad de la Tierra (aproximadamente 29.78 km/s)
    0.0, 29780.0  # Velocidad de L5 (aproximadamente 29.78 km/s)
]

# Ecuaciones diferenciales del problema de los tres cuerpos
def three_body_equations(w, t, Ms, Mt, Ml, G):
    x_s, y_s, x_t, y_t, x_l, y_l, vx_t, vy_t, vx_l, vy_l = w
    
    # Distancias
    r_st = np.sqrt((x_t - x_s)**2 + (y_t - y_s)**2)  # Sol-Tierra
    r_sl = np.sqrt((x_l - x_s)**2 + (y_l - y_s)**2)  # Sol-Luna
    r_tl = np.sqrt((x_l - x_t)**2 + (y_l - y_t)**2)  # Tierra-Luna
    
    # Ecuaciones de movimiento
    ax_t = -G * (Ms * (x_t - x_s) / r_st**3 + Ml * (x_t - x_l) / r_tl**3)
    ay_t = -G * (Ms * (y_t - y_s) / r_st**3 + Ml * (y_t - y_l) / r_tl**3)
    ax_l = -G * (Ms * (x_l - x_s) / r_sl**3 + Mt * (x_l - x_t) / r_tl**3)
    ay_l = -G * (Ms * (y_l - y_s) / r_sl**3 + Mt * (y_l - y_t) / r_tl**3)

    # Derivadas
    dx_s = 0  # El Sol está quieto
    dy_s = 0  # El Sol está quieto
    dx_t = vx_t
    dy_t = vy_t
    dx_l = vx_l
    dy_l = vy_l
    dvx_t = ax_t
    dvy_t = ay_t
    dvx_l = ax_l
    dvy_l = ay_l

    return [dx_s, dy_s, dx_t, dy_t, dx_l, dy_l, dvx_t, dvy_t, dvx_l, dvy_l]

# Exponentes de Lyapunov (con el algoritmo de Wolf)
def lyapunov_exponent(w, t, delta=1e-5):
    w0 = np.array(w)
    w1 = np.array(w) + delta  # Perturbación en la posición
    
    # Resolución de la ecuación de perturbaciones para las dos condiciones iniciales
    perturbation = odeint(three_body_equations, w1, t, args=(Ms, Mt, Ml, G))
    original = odeint(three_body_equations, w0, t, args=(Ms, Mt, Ml, G))
    
    # Separación entre las trayectorias
    delta_r = np.linalg.norm(perturbation - original, axis=1)
    
    # Exponente de Lyapunov (promedio)
    lyapunov_exp = np.mean(np.log(delta_r / delta))
    return lyapunov_exp

# Calcular el exponente de Lyapunov para diferentes valores de delta
deltas = np.logspace(-10, -2, 100)  # Valores de delta en escala logarítmica
lyapunov_values_euler = []
lyapunov_values_L5 = []

# Tiempo de simulación
t = np.linspace(0, 365 * 24 * 3600, 10000)  # 1 año en segundos

# Calcular el exponente de Lyapunov para cada delta para la configuración circular de Euler
for delta in deltas:
    lyapunov_exp = lyapunov_exponent(initial_conditions_euler, t, delta)
    lyapunov_values_euler.append(lyapunov_exp)

# Calcular el exponente de Lyapunov para cada delta para el punto L5
for delta in deltas:
    lyapunov_exp_L5 = lyapunov_exponent(initial_conditions_L5, t, delta)
    lyapunov_values_L5.append(lyapunov_exp_L5)

# Graficar el exponente de Lyapunov en función de delta para ambas configuraciones
plt.figure(figsize=(8, 6))
plt.plot(deltas, lyapunov_values_euler, label="Configuración Circular de Euler", color='b')
plt.plot(deltas, lyapunov_values_L5, label="Punto L5", color='r')
plt.xscale('log')  # Escala logarítmica para delta
plt.yscale('log')  # Escala logarítmica para el exponente de Lyapunov
plt.xlabel('Delta')
plt.ylabel('Exponente de Lyapunov')
plt.title('Exponente de Lyapunov en función de Delta')
plt.legend()
plt.grid(True)
plt.show()

