import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Definir las ecuaciones del movimiento para el problema de los tres cuerpos
def three_body(t, y, mu):
    # Desempaquetamos las condiciones iniciales
    x1, y1, z1, vx1, vy1, vz1, x2, y2, z2, vx2, vy2, vz2, x3, y3, z3, vx3, vy3, vz3 = y
    
    # Calculamos las distancias entre los cuerpos
    r12 = np.sqrt((x2 - x1)**2 + (y2 - y1)**2 + (z2 - z1)**2)
    r13 = np.sqrt((x3 - x1)**2 + (y3 - y1)**2 + (z3 - z1)**2)
    r23 = np.sqrt((x3 - x2)**2 + (y3 - y2)**2 + (z3 - z2)**2)
    
    # Ecuaciones de movimiento para cada cuerpo
    ax1 = -mu * (x1 - x2) / r12**3 - mu * (x1 - x3) / r13**3
    ay1 = -mu * (y1 - y2) / r12**3 - mu * (y1 - y3) / r13**3
    az1 = -mu * (z1 - z2) / r12**3 - mu * (z1 - z3) / r13**3
    # Cuerpo 2 (Tierra)
    ax2 = -mu * (x2 - x1) / r12**3 - mu * (x2 - x3) / r23**3
    ay2 = -mu * (y2 - y1) / r12**3 - mu * (y2 - y3) / r23**3
    az2 = -mu * (z2 - z1) / r12**3 - mu * (z2 - z3) / r23**3
    # Cuerpo 3 (Asteroide)
    ax3 = -mu * (x3 - x1) / r13**3 - mu * (x3 - x2) / r23**3
    ay3 = -mu * (y3 - y1) / r13**3 - mu * (y3 - y2) / r23**3
    az3 = -mu * (z3 - z1) / r13**3 - mu * (z3 - z2) / r23**3
    
    # Derivadas de las posiciones y velocidades
    dydt = [
        vx1, vy1, vz1, ax1, ay1, az1, 
        vx2, vy2, vz2, ax2, ay2, az2,
        vx3, vy3, vz3, ax3, ay3, az3
    ]
    return dydt
# Función para calcular el MEGNO
def megno(dv, norm_dv_initial, t_values):
    norm_dv_dot = np.linalg.norm(np.gradient(dv, axis=1), axis=0)
    Y_t = 2 * np.cumsum(norm_dv_dot / norm_dv_initial) / t_values
    return Y_t

# Función para calcular el OMEGNO (Oscillatory MEGNO)
def omegno(dv, norm_dv_initial, t_values):
    norm_dv_dot = np.linalg.norm(np.gradient(dv, axis=1), axis=0)
    
    # Descomposición en componentes oscilatorias
    oscillatory_component = np.sin(norm_dv_dot)
    
    # OMEGNO: promedia las componentes oscilatorias y las exponenciales
    OMEGNO = 2 * np.cumsum(oscillatory_component / norm_dv_initial) / t_values
    return OMEGNO

# Función para calcular el Lyapunov Indicator (LI)
def lyapunov_indicator(dv, norm_dv_initial, t_values):
    norm_dv = np.linalg.norm(dv, axis=0)
    LI = np.log(norm_dv / norm_dv_initial) / t_values
    return LI

# Función para resolver el sistema y calcular los indicadores
def calculate_indicators(mu, initial_conditions, time_span, perturbation):
    # Resolvemos el sistema con las condiciones iniciales originales
    sol1 = solve_ivp(three_body, time_span, initial_conditions, args=(mu,), method='RK45', t_eval=np.linspace(time_span[0], time_span[1], 1000))
    
    # Resolvemos el sistema con condiciones perturbadas
    perturbed_conditions = initial_conditions + perturbation
    sol2 = solve_ivp(three_body, time_span, perturbed_conditions, args=(mu,), method='RK45', t_eval=np.linspace(time_span[0], time_span[1], 1000))
    
    # Calcular el Lyapunov Indicator (LI)
    dv = sol2.y - sol1.y  # Desviación entre las trayectorias
    norm_dv_initial = np.linalg.norm(dv[:, 0])  # Norma del vector de desviación inicial
    LI = lyapunov_indicator(dv, norm_dv_initial, sol1.t)
    
    # Calcular el OMEGNO
    OMEGNO_t = omegno(dv, norm_dv_initial, sol1.t)
    
    # Promedio del OMEGNO
    avg_OMEGNO = np.mean(OMEGNO_t)
    
    return LI, OMEGNO_t, avg_OMEGNO

# Condiciones iniciales para órbitas circulares
def circular_orbit_conditions(R):
    # Constantes
    G = 6.67430e-11  # Constante gravitacional en m^3 kg^-1 s^-2
    M_sol = 1.989e30  # Masa del Sol en kg
    
    # Velocidad de la Tierra en la órbita circular
    v_Tierra = np.sqrt(G * M_sol / R)  # Velocidad orbital de la Tierra
    
    # Cuerpo 1 (Sol): está en el origen
    x1, y1, z1, vx1, vy1, vz1 = 0, 0, 0, 0, 0, 0
    
    # Cuerpo 2 (Tierra): a una distancia R, con velocidad perpendicular
    x2, y2, z2 = R, 0, 0
    vx2, vy2, vz2 = 0, v_Tierra, 0
    
    # Cuerpo 3 (Tercer cuerpo): está en órbita circular, a una distancia R
    x3, y3, z3 = R + 1e9, 0, 0  # A una distancia ligeramente diferente de R
    vx3, vy3, vz3 = 0, np.sqrt(G * M_sol / (R + 1e9)), 0  # Velocidad ajustada
    
    # Devolvemos las condiciones iniciales para los tres cuerpos
    initial_conditions = [x1, y1, z1, vx1, vy1, vz1, x2, y2, z2, vx2, vy2, vz2, x3, y3, z3, vx3, vy3, vz3]
    
    return initial_conditions

# Parámetros de masa y tiempo
mu = 0.0123  # Parametro de masa reducido (aproximación Sol-Tierra)
R = 1.496e11  # Distancia entre el Sol y la Tierra (1 UA en metros)
time_span = (0, 100)  # Tiempo de simulación (1000 días)
perturbation = np.array([1e-6] * 18)  # Perturbación pequeña para los indicadores

# Condiciones iniciales para órbitas circulares
initial_conditions_circular = circular_orbit_conditions(R)

# Calcular los indicadores para el sistema con órbitas circulares
LI, OMEGNO_t, avg_OMEGNO = calculate_indicators(mu, initial_conditions_circular, time_span, perturbation)

# Mostrar los resultados
print(f"El Lyapunov Indicator (LI) para el sistema con órbitas circulares es: {LI[-1]}")
print(f"El valor promedio del OMEGNO para el sistema con órbitas circulares es: {avg_OMEGNO}")

# Graficar el OMEGNO
plt.plot(OMEGNO_t)
plt.xlabel('Tiempo')
plt.ylabel('OMEGNO')
plt.title('OMEGNO vs Tiempo para el sistema con órbitas circulares')
plt.show()

