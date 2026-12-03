import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Constantes
G = 6.67430e-11  # Constante de gravitación universal en m^3/kg/s^2
Ms = 1.989e30  # Masa del Sol en kg
Mt = 5.972e24  # Masa de la Tierra en kg
Ml = 7.348e22  # Masa de la Luna en kg
R_te = 1.496e11  # Distancia Tierra-Sol en metros
R_tl = 3.844e8  # Distancia Tierra-Luna en metros

# Ecuaciones diferenciales del problema de los tres cuerpos
def three_body_equations(t, w, Ms, Mt, Ml, G):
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

# Método de Wolf para calcular el exponente de Lyapunov
def lyapunov_exponent_wolf(w, t, Ms, Mt, Ml, G, delta=1e-5):
    """
    Calcula el exponente de Lyapunov usando el método de Wolf.
    """
    # Cálculo de la perturbación inicial
    w0 = np.array(w)
    w1 = np.array(w) + delta  # Perturbación en la posición
    
    # Resolver para el sistema perturbado y no perturbado usando RK45
    solution_perturb = solve_ivp(three_body_equations, [t[0], t[-1]], w1, t_eval=t, args=(Ms, Mt, Ml, G), method='RK45')
    solution_original = solve_ivp(three_body_equations, [t[0], t[-1]], w0, t_eval=t, args=(Ms, Mt, Ml, G), method='RK45')

    # Asegurarse de que ambos conjuntos de soluciones tienen los mismos tiempos
    t_perturb = solution_perturb.t
    t_original = solution_original.t
    
    # Interpolación para asegurarse de que ambos conjuntos de soluciones tengan el mismo tamaño de tiempo
    if len(t_perturb) != len(t_original):
        # Usamos interpolación si los tiempos no coinciden exactamente
        from scipy.interpolate import interp1d
        interpolator_perturb = interp1d(t_perturb, solution_perturb.y[:2, :], axis=1, kind='linear', fill_value="extrapolate")
        interpolator_original = interp1d(t_original, solution_original.y[:2, :], axis=1, kind='linear', fill_value="extrapolate")
        
        delta_r = np.linalg.norm(interpolator_perturb(t_original) - interpolator_original(t_original), axis=0)
    else:
        # Si los tiempos coinciden, simplemente calculamos la diferencia
        delta_r = np.linalg.norm(solution_perturb.y[:2, :] - solution_original.y[:2, :], axis=0)
    
    # Exponente de Lyapunov (promedio)
    lyapunov_exp = np.mean(np.log(delta_r / delta))
    return lyapunov_exp

# Definir las condiciones iniciales para L4 (por ejemplo)
theta_L4 = np.pi / 3  # 60 grados para L4
x_L4 = R_te * np.cos(theta_L4)
y_L4 = R_te * np.sin(theta_L4)

# Condiciones iniciales para L4
initial_conditions_L4 = [
    0.0, 0.0,  # Sol
    R_te, 0.0,  # Tierra
    x_L4, y_L4,  # Luna en L4
    0.0, 29780.0,  # Velocidad Tierra (aproximadamente 29.78 km/s)
    -1022.0, 0.0  # Velocidad Luna (aproximadamente 1022 m/s)
]

# Calcular el exponente de Lyapunov usando Wolf para L4
deltas = np.logspace(-10, -2, 100)
lyapunov_values_L4 = []

# Tiempo de simulación
t = np.linspace(0, 365 * 24 * 3600, 10000)  # 1 año en segundos

# Calcular el exponente de Lyapunov para cada delta para la configuración L4
for delta in deltas:
    lyapunov_exp = lyapunov_exponent_wolf(initial_conditions_L4, t, Ms, Mt, Ml, G, delta)
    lyapunov_values_L4.append(lyapunov_exp)

# Graficar el exponente de Lyapunov en función de delta para L4
plt.figure(figsize=(10, 6))
plt.plot(deltas, lyapunov_values_L4, label="L4", color='b')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Delta')
plt.ylabel('Exponente de Lyapunov')
plt.title('Exponente de Lyapunov usando el método de Wolf en L4')
plt.legend()
plt.grid(True)
plt.show()
