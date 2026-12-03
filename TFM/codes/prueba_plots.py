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

# Obtener la trayectoria de la Luna con o sin perturbación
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

# Condiciones iniciales para L4
L4_x = R_te * (1 - np.sqrt(3)/2)
L4_y = R_te * (np.sqrt(3)/2)
initial_conditions_L4 = [
    0.0, 0.0,  # Sol
    R_te, 0.0,  # Tierra
    L4_x, L4_y,  # Luna en L4
    0.0, 0.0,     # Asumimos al Sol en reposo
    0.0, 29780.0,  # Tierra velocidad en m/s, aproximadamente 29.78 km/s
    -1022.0, 0.0  # Luna, velocidad en el L4, aproximadamente 1022 m/s
]

# Condiciones iniciales para L5
theta_L5 = -np.pi / 3  # 60 grados para L5
L5_x = R_te * np.cos(theta_L5)
L5_y = R_te * np.sin(theta_L5)
initial_conditions_L5 = [
    0.0, 0.0,  # Sol
    R_te, 0.0,  # Tierra
    L5_x, L5_y,  # Luna en L5
    0.0, 0.0,     # Asumimos al Sol en reposo
    0.0, 29780.0,  # Tierra velocidad en m/s, aproximadamente 29.78 km/s
    -1022.0, 0.0  # Luna, velocidad en el L5, aproximadamente 1022 m/s
]

# Condiciones iniciales para la configuración Circular de Euler
theta_euler = np.pi / 3  # 120 grados entre los cuerpos
x_euler = R_te * np.cos(0)  # Tierra
y_euler = R_te * np.sin(0)
x_euler_luna = R_te * np.cos(theta_euler)  # Luna
y_euler_luna = R_te * np.sin(theta_euler)
initial_conditions_euler = [
    0.0, 0.0,  # Sol
    x_euler, y_euler,  # Tierra
    x_euler_luna, y_euler_luna,  # Luna
    0.0, 0.0,     # Asumimos al Sol en reposo
    0.0, 29780.0,  # Tierra velocidad en m/s, aproximadamente 29.78 km/s
    0.0, 29780.0  # Velocidad Luna (aproximadamente 29.78 km/s)
]

# Obtener las trayectorias para las tres configuraciones y sus perturbaciones
luna_x_L4_no_perturbada, luna_y_L4_no_perturbada = get_trajectory(initial_conditions_L4, t, perturbation_delta=0)
luna_x_L4_perturbada, luna_y_L4_perturbada = get_trajectory(initial_conditions_L4, t, perturbation_delta=1e9)

luna_x_L5_no_perturbada, luna_y_L5_no_perturbada = get_trajectory(initial_conditions_L5, t, perturbation_delta=0)
luna_x_L5_perturbada, luna_y_L5_perturbada = get_trajectory(initial_conditions_L5, t, perturbation_delta=1e9)

luna_x_euler_no_perturbada, luna_y_euler_no_perturbada = get_trajectory(initial_conditions_euler, t, perturbation_delta=0)
luna_x_euler_perturbada, luna_y_euler_perturbada = get_trajectory(initial_conditions_euler, t, perturbation_delta=1e9)

# Graficar las trayectorias de las tres configuraciones (L4, L5, Euler) en un solo gráfico
fig, axs = plt.subplots(1, 3, figsize=(18, 6))

# L4
axs[0].plot(luna_x_L4_no_perturbada, luna_y_L4_no_perturbada, label="Luna No Perturbada", color="blue")
axs[0].plot(luna_x_L4_perturbada, luna_y_L4_perturbada, label="Luna Perturbada", color="red", linestyle="--")
axs[0].set_title('Trayectoria Luna en L4')
axs[0].set_xlabel('Posición X (m)')
axs[0].set_ylabel('Posición Y (m)')
axs[0].legend()
axs[0].grid(True)

# L5
axs[1].plot(luna_x_L5_no_perturbada, luna_y_L5_no_perturbada, label="Luna No Perturbada", color="blue")
axs[1].plot(luna_x_L5_perturbada, luna_y_L5_perturbada, label="Luna Perturbada", color="red", linestyle="--")
axs[1].set_title('Trayectoria Luna en L5')
axs[1].set_xlabel('Posición X (m)')
axs[1].set_ylabel('Posición Y (m)')
axs[1].legend()
axs[1].grid(True)

# Euler
axs[2].plot(luna_x_euler_no_perturbada, luna_y_euler_no_perturbada, label="Luna No Perturbada", color="blue")
axs[2].plot(luna_x_euler_perturbada, luna_y_euler_perturbada, label="Luna Perturbada", color="red", linestyle="--")
axs[2].set_title('Trayectoria Luna en Euler')
axs[2].set_xlabel('Posición X (m)')
axs[2].set_ylabel('Posición Y (m)')
axs[2].legend()
axs[2].grid(True)

# Mostrar el gráfico
plt.tight_layout()
plt.show()
