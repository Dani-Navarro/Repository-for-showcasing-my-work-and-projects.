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

# Posiciones en el sistema de coordenadas galácticas
# Usamos el punto L4 en el sistema Sol-Tierra-Luna

# Puntos L4: en el triángulo equilátero
L4_x = R_te * (1 - np.sqrt(3)/2)
L4_y = R_te * (np.sqrt(3)/2)

# Condiciones iniciales: Sol en el origen, Tierra en (R_te, 0), Luna en L4
initial_conditions = [
    0.0, 0.0,  # Sol
    R_te, 0.0,  # Tierra
    L4_x, L4_y,  # Luna en el punto L4
    0.0, 0.0,     # Asumimos al Sol en reposo
    0.0, 29780.0,  # Tierra velocidad en m/s, aproximadamente 29.78 km/s
    -1022.0, 0.0  # Luna, velocidad en el L4, aproximadamente 1022 m/s
]

# Ecuaciones diferenciales del problema de los tres cuerpos
def three_body_equations(w, t, Ms, Mt, Ml, G):
    x_s, y_s, x_t, y_t, x_l, y_l, vx_s, vy_s, vx_t, vy_t, vx_l, vy_l = w
    
    # Distancias
    r_st = np.sqrt((x_t - x_s)**2 + (y_t - y_s)**2)  # Sol-Tierra
    r_sl = np.sqrt((x_l - x_s)**2 + (y_l - y_s)**2)  # Sol-Luna
    r_tl = np.sqrt((x_l - x_t)**2 + (y_l - y_t)**2)  # Tierra-Luna
    
    # Ecuaciones de movimiento
    ax_s = -G * (Mt * (x_s - x_t) / r_st**3 + Ml * (x_s - x_l) / r_sl**3)
    ay_s = -G * (Mt * (y_s - y_t) / r_st**3 + Ml * (y_s - y_l) / r_sl**3)
    ax_t = -G * (Ms * (x_t - x_s) / r_st**3 + Ml * (x_t - x_l) / r_tl**3)
    ay_t = -G * (Ms * (y_t - y_s) / r_st**3 + Ml * (y_t - y_l) / r_tl**3)
    ax_l = -G * (Ms * (x_l - x_s) / r_sl**3 + Mt * (x_l - x_t) / r_tl**3)
    ay_l = -G * (Ms * (y_l - y_s) / r_sl**3 + Mt * (y_l - y_t) / r_tl**3)

    # Derivadas
    dx_s = vx_s
    dy_s = vy_s
    dx_t = vx_t
    dy_t = vy_t
    dx_l = vx_l
    dy_l = vy_l
    dvx_s = ax_s
    dvy_s = ay_s
    dvx_t = ax_t
    dvy_t = ay_t
    dvx_l = ax_l
    dvy_l = ay_l

    return [dx_s, dy_s, dx_t, dy_t, dx_l, dy_l, dvx_s, dvy_s, dvx_t, dvy_t, dvx_l, dvy_l]

# Tiempo de simulación
t = np.linspace(0, 365 * 24 * 3600, 10000)  # 1 año en segundos

# Resolviendo las ecuaciones diferenciales
solution = odeint(three_body_equations, initial_conditions, t, args=(Ms, Mt, Ml, G))

# Exponentes de Lyapunov
def lyapunov_exponent(w, t, delta=1e-5):
    """
    Calcula el exponente de Lyapunov usando el método de Wolf.
    """
    # Cálculo de la perturbación inicial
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

# Calcular el exponente de Lyapunov
lyapunov_exp = lyapunov_exponent(initial_conditions, t)
print("Exponente de Lyapunov:", lyapunov_exp)

# Graficar las trayectorias
plt.figure(figsize=(8, 6))
plt.plot(solution[:, 0], solution[:, 1], label="Sol")
plt.plot(solution[:, 2], solution[:, 3], label="Tierra")
plt.plot(solution[:, 4], solution[:, 5], label="Luna")
plt.title('Trayectorias del sistema Sol-Tierra-Luna')
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.legend()
plt.show()
