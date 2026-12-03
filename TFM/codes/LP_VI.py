import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Definir las ecuaciones del movimiento para el problema de los tres cuerpos
def three_body(t, y, mu):
    x1, y1, z1, vx1, vy1, vz1, x2, y2, z2, vx2, vy2, vz2, x3, y3, z3, vx3, vy3, vz3 = y
    
    # Calculamos las distancias entre los cuerpos
    r12 = np.sqrt((x2 - x1)**2 + (y2 - y1)**2 + (z2 - z1)**2)
    r13 = np.sqrt((x3 - x1)**2 + (y3 - y1)**2 + (z3 - z1)**2)
    r23 = np.sqrt((x3 - x2)**2 + (y3 - y2)**2 + (z3 - z2)**2)
    
    # Ecuaciones de movimiento para cada cuerpo
    ax1 = -mu * (x1 - x2) / r12**3 - mu * (x1 - x3) / r13**3
    ay1 = -mu * (y1 - y2) / r12**3 - mu * (y1 - y3) / r13**3
    az1 = -mu * (z1 - z2) / r12**3 - mu * (z1 - z3) / r13**3
    # Cuerpo 2 (Sol)
    ax2 = -mu * (x2 - x1) / r12**3 - mu * (x2 - x3) / r23**3
    ay2 = -mu * (y2 - y1) / r12**3 - mu * (y2 - y3) / r23**3
    az2 = -mu * (z2 - z1) / r12**3 - mu * (z2 - z3) / r23**3
    # Cuerpo 3 (Tierra)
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

# Función para calcular el Lyapunov Indicator (LI)
def lyapunov_indicator(dv, norm_dv_initial, t_values):
    norm_dv = np.linalg.norm(dv, axis=0)
    LI = np.log(norm_dv / norm_dv_initial) / t_values
    return LI

# Función para calcular el MEGNO
def megno(dv, norm_dv_initial, t_values):
    norm_dv_dot = np.linalg.norm(np.gradient(dv, axis=1), axis=0)
    Y_t = 2 * np.cumsum(norm_dv_dot / norm_dv_initial) / t_values
    return Y_t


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
    
    # Calcular el MEGNO
    Y_t = megno(dv, norm_dv_initial, sol1.t)
    
    # Promedio del MEGNO
    avg_Y = np.mean(Y_t)
    
    return LI, Y_t, avg_Y

# Parámetros iniciales
mu = 0.0123  # Parametro de masa reducido
G = 6.67430e-11  # Constante gravitacional en m^3 kg^-1 s^-2
M_sol = 1.989e30  # Masa del Sol en kg

# Definimos las condiciones iniciales para el punto L4 en el sistema Sol-Tierra
def l4_conditions(R):
    # Constantes
    G = 6.67430e-11  # Constante gravitacional en m^3 kg^-1 s^-2
    M_sol = 1.989e30  # Masa del Sol en kg
    
    # Velocidad en el punto L4
    v_L = np.sqrt(G * M_sol / R**2)
    
    # Condiciones iniciales del punto L4 (en coordenadas cartesianas 2D)
    x_L = R / 2
    y_L = np.sqrt(3) / 2 * R
    z_L = 0
    
    # Velocidades en el punto L4
    v_x = -v_L / 2
    v_y = np.sqrt(3) / 2 * v_L
    v_z = 0
    
    # Devolvemos las condiciones iniciales
    initial_conditions = [x_L, y_L, z_L, v_x, v_y, v_z]
    
    return initial_conditions

# Ejemplo de uso:
R = 1.496e11  # Distancia en metros (1 UA)
initial_conditions_L4 = l4_conditions(R)

print("Condiciones iniciales para el punto L4:")
print("Posición (x, y, z):", initial_conditions_L4[:3])
print("Velocidad (vx, vy, vz):", initial_conditions_L4[3:])

# Condiciones iniciales para los tres cuerpos
# Suponemos que el Sol está en el origen (0,0,0) y la Tierra en (R, 0, 0)
x_sol, y_sol, z_sol, vx_sol, vy_sol, vz_sol = 0, 0, 0, 0, 0, 0
x_earth, y_earth, z_earth, vx_earth, vy_earth, vz_earth = R, 0, 0, 0, np.sqrt(G * M_sol / R), 0

# Inicializamos el sistema completo con las condiciones para los tres cuerpos
initial_conditions = [x_sol, y_sol, z_sol, vx_sol, vy_sol, vz_sol] + initial_conditions_L4 + [x_earth, y_earth, z_earth, vx_earth, vy_earth, vz_earth]

# Definir el intervalo de tiempo de la simulación
time_span = (0, 100)  # Tiempo de simulación en segundos

# Perturbación en las condiciones iniciales (muy pequeña para obtener el indicador)
perturbation = np.array([1e-6] * len(initial_conditions))  

# Calcular los indicadores
LI, Y_t, avg_Y = calculate_indicators(mu, initial_conditions, time_span, perturbation)

# Mostrar los resultados
print(f"El Lyapunov Indicator (LI) es: {LI[-1]}")
print(f"El valor promedio del MEGNO es: {avg_Y}")

# Graficar el MEGNO
plt.plot(Y_t)
plt.xlabel('Tiempo')
plt.ylabel('MEGNO')
plt.title('MEGNO vs Tiempo')
plt.show()

