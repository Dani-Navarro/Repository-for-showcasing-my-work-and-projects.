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

# Función para calcular OMEGNO (Orthogonal Fast Lyapunov Indicator)
def OMEGNO(w, t, Ms, Mt, Ml, G, delta=1e-5):
    """
    Calcula el indicador OMEGNO (Orthogonal Fast Lyapunov Indicator) para el problema de los tres cuerpos.
    """
    # Vector perturbado y no perturbado
    w0 = np.array(w)
    w1 = np.array(w) + delta  # Perturbación en la posición
    
    # Resolver para el sistema perturbado y no perturbado
    perturbation = odeint(three_body_equations, w1, t, args=(Ms, Mt, Ml, G))
    original = odeint(three_body_equations, w0, t, args=(Ms, Mt, Ml, G))
    
    # Calcula la distancia entre las trayectorias perturbadas y no perturbadas
    delta_r = np.linalg.norm(perturbation - original, axis=1)
    
    # Exponente de Lyapunov
    lyapunov_exp = np.mean(np.log(delta_r / delta))
    
    # OMEGNO: cálculo del indicador (basado en la divergencia de trayectorias)
    omega_no = np.mean(np.log(delta_r))  # Promedio de la divergencia
    
    return lyapunov_exp, omega_no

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

# Definición de las configuraciones iniciales para L4, L5 y Euler

# Posición de L4 y L5 (triángulo equilátero)
theta_L4_L5 = np.pi / 3  # 60 grados para L4 y -60 grados para L5
x_L4 = R_te * np.cos(theta_L4_L5)
y_L4 = R_te * np.sin(theta_L4_L5)

x_L5 = R_te * np.cos(-theta_L4_L5)  # Para L5, 60 grados detrás de la Tierra
y_L5 = R_te * np.sin(-theta_L4_L5)

# Configuración Circular de Euler: Triángulo equilátero
theta_euler = np.pi / 3  # 120 grados entre los cuerpos
x_euler = R_te * np.cos(0)  # Tierra
y_euler = R_te * np.sin(0)

x_euler_luna = R_te * np.cos(theta_euler)  # Luna
y_euler_luna = R_te * np.sin(theta_euler)

# Condiciones iniciales para L4
initial_conditions_L4 = [
    0.0, 0.0,  # Sol
    R_te, 0.0,  # Tierra
    x_L4, y_L4,  # Luna en L4
    0.0, 29780.0,  # Velocidad Tierra (aproximadamente 29.78 km/s)
    -1022.0, 0.0  # Velocidad Luna (aproximadamente 1022 m/s)
]

# Condiciones iniciales para L5
initial_conditions_L5 = [
    0.0, 0.0,  # Sol
    R_te, 0.0,  # Tierra
    x_L5, y_L5,  # Luna en L5
    0.0, 29780.0,  # Velocidad Tierra (aproximadamente 29.78 km/s)
    -1022.0, 0.0  # Velocidad Luna (aproximadamente 1022 m/s)
]

# Condiciones iniciales para la configuración Circular de Euler
initial_conditions_euler = [
    0.0, 0.0,  # Sol
    x_euler, y_euler,  # Tierra
    x_euler_luna, y_euler_luna,  # Luna
    0.0, 29780.0,  # Velocidad Tierra (aproximadamente 29.78 km/s)
    0.0, 29780.0  # Velocidad Luna (aproximadamente 29.78 km/s)
]

# Calcular OMEGNO para diferentes configuraciones y valores de delta
deltas = np.logspace(-10, -2, 100)
lyapunov_values_L4 = []
omega_no_values_L4 = []
lyapunov_values_L5 = []
omega_no_values_L5 = []
lyapunov_values_euler = []
omega_no_values_euler = []

# Tiempo de simulación
t = np.linspace(0, 365 * 24 * 3600, 10000)  # 1 año en segundos

# Calcular OMEGNO para L4
for delta in deltas:
    lyapunov_exp, omega_no = OMEGNO(initial_conditions_L4, t, Ms, Mt, Ml, G, delta)
    lyapunov_values_L4.append(lyapunov_exp)
    omega_no_values_L4.append(omega_no)

# Calcular OMEGNO para L5
for delta in deltas:
    lyapunov_exp, omega_no = OMEGNO(initial_conditions_L5, t, Ms, Mt, Ml, G, delta)
    lyapunov_values_L5.append(lyapunov_exp)
    omega_no_values_L5.append(omega_no)

# Calcular OMEGNO para la configuración Circular de Euler
for delta in deltas:
    lyapunov_exp, omega_no = OMEGNO(initial_conditions_euler, t, Ms, Mt, Ml, G, delta)
    lyapunov_values_euler.append(lyapunov_exp)
    omega_no_values_euler.append(omega_no)

# Graficar el OMEGNO para las tres configuraciones
plt.figure(figsize=(10, 6))
plt.plot(deltas, omega_no_values_L4, label="L4", color='b')
plt.plot(deltas, omega_no_values_L5, label="L5", color='r')
plt.plot(deltas, omega_no_values_euler, label="Euler", color='g')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Delta')
plt.ylabel('OMEGNO')
plt.title('OMEGNO en función de Delta para diferentes configuraciones')
plt.legend()
plt.grid(True)
plt.show()
