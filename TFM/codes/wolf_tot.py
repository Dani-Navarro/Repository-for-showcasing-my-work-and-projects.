import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Constantes del problema
G = 1  # Constante gravitacional
m1, m2, m3 = 1, 1, 1  # Masas de las partículas

# Condiciones iniciales
r1_0 = np.array([0, 0])
r2_0 = np.array([1, 0])
r3_0 = np.array([0.5, np.sqrt(3)/2])
v1_0 = np.array([0, 0.5])
v2_0 = np.array([0, -0.5])
v3_0 = np.array([0, 0])

# Función que describe las ecuaciones del movimiento
def derivs(t, state):
    r1, r2, r3 = state[:2], state[2:4], state[4:6]
    v1, v2, v3 = state[6:8], state[8:10], state[10:12]
    
    # Distancias entre las partículas
    r12 = np.linalg.norm(r1 - r2)
    r13 = np.linalg.norm(r1 - r3)
    r23 = np.linalg.norm(r2 - r3)
    
    # Aceleraciones
    a1 = -G * m2 * (r1 - r2) / r12**3 - G * m3 * (r1 - r3) / r13**3
    a2 = -G * m1 * (r2 - r1) / r12**3 - G * m3 * (r2 - r3) / r23**3
    a3 = -G * m1 * (r3 - r1) / r13**3 - G * m2 * (r3 - r2) / r23**3
    
    # Derivadas de las posiciones y velocidades
    dr1dt = v1
    dr2dt = v2
    dr3dt = v3
    dv1dt = a1
    dv2dt = a2
    dv3dt = a3
    
    return np.concatenate([dr1dt, dr2dt, dr3dt, dv1dt, dv2dt, dv3dt])

# Condiciones iniciales del sistema
initial_state = np.concatenate([r1_0, r2_0, r3_0, v1_0, v2_0, v3_0])

# Tiempo de integración
t_span = (0, 10)
t_eval = np.linspace(*t_span, 1000)

# Resolver las ecuaciones del movimiento para obtener la evolución de las posiciones y velocidades
solution = solve_ivp(derivs, t_span, initial_state, t_eval=t_eval)

# Extraer las posiciones y velocidades
r1, r2, r3 = solution.y[:2, :], solution.y[2:4, :], solution.y[4:6, :]
v1, v2, v3 = solution.y[6:8, :], solution.y[8:10, :], solution.y[10:12, :]

# Algoritmo de Wolf para calcular el exponente de Lyapunov
def lyapunov_exponent(solution, initial_state, epsilon=1e-8, time_step=0.01, max_steps=10000):
    """
    Cálculo del exponente de Lyapunov utilizando el algoritmo de Wolf et al. (1985).
    """
    
    # Paso 1: Inicializar las trayectorias
    r1_0, r2_0, r3_0 = initial_state[:2], initial_state[2:4], initial_state[4:6]
    v1_0, v2_0, v3_0 = initial_state[6:8], initial_state[8:10], initial_state[10:12]
    
    # Paso 2: Perturbar ligeramente la posición inicial de una de las partículas
    r1_perturbed = r1_0 + epsilon * np.random.randn(2)  # Perturbación en la posición de la partícula 1
    
    # Resolver el sistema de ecuaciones para las trayectorias perturbadas
    perturbed_state = np.concatenate([r1_perturbed, r2_0, r3_0, v1_0, v2_0, v3_0])
    perturbed_solution = solve_ivp(derivs, t_span, perturbed_state, t_eval=solution.t)
    
    # Paso 3: Evolucionar ambas trayectorias (original y perturbada)
    distance = np.zeros_like(solution.t)  # Para almacenar las distancias entre las trayectorias
    for i in range(len(solution.t)):
        # Calcular la distancia entre las trayectorias original y perturbada
        distance[i] = np.linalg.norm(solution.y[:2, i] - perturbed_solution.y[:2, i])
    
    # Paso 4: Reemplazo (cuando la distancia entre las trayectorias se vuelve suficientemente grande)
    count = 0
    lyapunov_exponent = 0
    for i in range(1, len(distance)):
        # Cuando la distancia se hace mayor que un umbral, realizamos el reemplazo
        if distance[i] > epsilon:
            # Normalizamos las diferencias para evitar que las trayectorias se separen demasiado
            perturbed_solution.y[:2, i] = solution.y[:2, i]
            count += 1
            
            # Calculamos la tasa de crecimiento exponencial
            lyapunov_exponent = np.log(distance[i] / distance[i-1]) / time_step
    
        if count >= max_steps:
            break
    
    return lyapunov_exponent

# Calcular el exponente de Lyapunov
lyapunov_exp = lyapunov_exponent(solution, initial_state)
print("Exponente de Lyapunov calculado:", lyapunov_exp)

# Visualizar las trayectorias
plt.figure(figsize=(8, 6))
plt.plot(r1[0], r1[1], label='Partícula 1')
plt.plot(r2[0], r2[1], label='Partícula 2')
plt.plot(r3[0], r3[1], label='Partícula 3')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Trayectorias de las Partículas en el Problema de los Tres Cuerpos')
plt.legend()
plt.grid(True)
plt.show()
