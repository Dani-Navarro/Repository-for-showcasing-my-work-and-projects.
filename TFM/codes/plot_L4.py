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

# Método de integración para obtener la trayectoria de la Luna
def get_trajectory(initial_conditions, t, perturbation_delta=0):
    # Si la perturbación no es cero, se aplica una perturbación a la Luna
    if perturbation_delta != 0:
        initial_conditions[4] += perturbation_delta  # Perturba la posición de la Luna en X
        initial_conditions[5] += perturbation_delta  # Perturba la posición de la Luna en Y

    # Resolver las ecuaciones diferenciales para las condiciones iniciales
    solution = odeint(three_body_equations, initial_conditions, t, args=(Ms, Mt, Ml, G))
    
    # Devolver las posiciones de la Luna a lo largo del tiempo
    return solution[:, 4], solution[:, 5]  # X y Y de la Luna

# Tiempo de simulación
t = np.linspace(0, 365 * 24 * 3600, 10000)  # 1 año en segundos

# Obtener la trayectoria de la Luna no perturbada
luna_x_no_perturbada, luna_y_no_perturbada = get_trajectory(initial_conditions, t, perturbation_delta=0)

# Obtener la trayectoria de la Luna perturbada (con una pequeña perturbación en la posición)
perturbation_delta = 1e9  # 1 km de perturbación en la posición
luna_x_perturbada, luna_y_perturbada = get_trajectory(initial_conditions, t, perturbation_delta)

# Graficar las trayectorias de la Luna perturbada y no perturbada
plt.figure(figsize=(8, 6))
plt.plot(luna_x_no_perturbada, luna_y_no_perturbada, label="Luna No Perturbada", color="blue")
plt.plot(luna_x_perturbada, luna_y_perturbada, label="Luna Perturbada", color="red", linestyle="--")

plt.title('Trayectorias de la Luna (Perturbada vs No Perturbada)')
plt.xlabel('Posición X (m)')
plt.ylabel('Posición Y (m)')
plt.legend()
plt.grid(True)
plt.show()
