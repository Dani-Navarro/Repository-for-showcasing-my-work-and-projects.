import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Ecuaciones del movimiento del CR3BP en el sistema sinódico
def cr3bp(t, y, mu):
    # Extraemos las variables del sistema
    x, y, z, u, v, w = y
    
    # Calcular las distancias a las dos estrellas
    r1 = np.sqrt((x - mu)**2 + y**2 + z**2)  # Distancia al primer cuerpo (más masivo)
    r2 = np.sqrt((x + (1 - mu))**2 + y**2 + z**2)  # Distancia al segundo cuerpo (menos masivo)
    
    # Ecuaciones del movimiento
    dxdt = u
    dydt = v
    dzdt = w
    dudt = 2 * v + x - (1 - mu) * (x - mu) / r1**3 - mu * (x + (1 - mu)) / r2**3
    dvdt = -2 * u + y - (1 - mu) * y / r1**3 - mu * y / r2**3
    dwdt = -(1 - mu) * z / r1**3 - mu * z / r2**3
    
    return [dxdt, dydt, dzdt, dudt, dvdt, dwdt]

# Función para calcular el exponente de Lyapunov
def lyapunov_exponent(dv, initial_dv, time):
    norm_dv = np.linalg.norm(dv, axis=0)
    norm_dv_initial = np.linalg.norm(initial_dv)
    lyapunov = np.log(norm_dv / norm_dv_initial) / time
    return lyapunov

# Función para calcular los exponentes de Lyapunov y otros indicadores
def calculate_lyapunov(mu, initial_conditions, time_span, perturbation):
    # Simulamos la trayectoria original
    sol1 = solve_ivp(cr3bp, time_span, initial_conditions, args=(mu,), method='RK45', t_eval=np.linspace(time_span[0], time_span[1], 1000))
    
    # Simulamos la trayectoria con una perturbación
    perturbed_conditions = initial_conditions + perturbation
    sol2 = solve_ivp(cr3bp, time_span, perturbed_conditions, args=(mu,), method='RK45', t_eval=np.linspace(time_span[0], time_span[1], 1000))
    
    # Calcular la desviación entre las trayectorias
    dv = sol2.y - sol1.y  # Desviación entre las trayectorias
    initial_dv = dv[:, 0]  # Desviación inicial
    time_values = sol1.t  # Valores de tiempo
    
    # Calcular el exponente de Lyapunov
    lyapunov = lyapunov_exponent(dv, initial_dv, time_values)
    
    return lyapunov

# Parámetros iniciales
mu_values = [0.3, 0.5]  # Relación de masa estelar
R = 1.496e11  # Distancia entre los dos cuerpos principales (1 UA en metros)
time_span = (0, 1000)  # Tiempo de simulación (en años)
perturbation = np.array([1e-6] * 6)  # Perturbación inicial pequeña para calcular la divergencia

# Condiciones iniciales para el planeta en el punto L4
def l4_conditions(R):
    # Velocidad en el punto L4
    v_L = np.sqrt(6.67430e-11 * 1.989e30 / R)
    
    # Condiciones iniciales del planeta en el punto L4
    x_L = R / 2
    y_L = np.sqrt(3) / 2 * R
    z_L = 0
    v_x = -v_L / 2
    v_y = np.sqrt(3) / 2 * v_L
    v_z = 0
    
    initial_conditions = [x_L, y_L, z_L, v_x, v_y, v_z]
    
    return initial_conditions

# Simulación para diferentes valores de mu y ρ0
results = []
for mu in mu_values:
    for rho_0 in [0.20, 0.30, 0.40, 0.474, 0.50]:
        initial_conditions_L4 = l4_conditions(R)
        lyapunov = calculate_lyapunov(mu, initial_conditions_L4, time_span, perturbation)
        results.append((mu, rho_0, lyapunov[-1]))  # Guardamos el valor final del exponente de Lyapunov

# Graficar los resultados
results = np.array(results)
plt.figure(figsize=(10, 6))

for mu in mu_values:
    subset = results[results[:, 0] == mu]
    plt.plot(subset[:, 1], subset[:, 2], label=f'μ = {mu}', marker='o')

plt.xlabel('ρ₀ (Distancia Relativa Inicial del Planeta)', fontsize=12)
plt.ylabel('Exponente Máximo de Lyapunov (MLE)', fontsize=12)
plt.title('Exponente Máximo de Lyapunov vs. ρ₀ para diferentes valores de μ', fontsize=14)
plt.legend()
plt.grid(True)
plt.show()
