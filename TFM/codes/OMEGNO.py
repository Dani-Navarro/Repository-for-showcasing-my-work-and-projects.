import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Constantes físicas
G = 6.67430e-11  # Constante gravitacional en m^3 kg^-1 s^-2

# Definir las ecuaciones del movimiento para el problema restringido de los tres cuerpos
def derivs(t, state, masses):
    x1, y1, z1, x2, y2, z2, x3, y3, z3, vx1, vy1, vz1, vx2, vy2, vz2, vx3, vy3, vz3 = state
    
    # Calcular las distancias entre los cuerpos
    r12 = np.sqrt((x2 - x1)**2 + (y2 - y1)**2 + (z2 - z1)**2)
    r13 = np.sqrt((x3 - x1)**2 + (y3 - y1)**2 + (z3 - z1)**2)
    r23 = np.sqrt((x3 - x2)**2 + (y3 - y2)**2 + (z3 - z2)**2)
    
    # Calcular las aceleraciones
    ax1 = -G * masses[1] * (x1 - x2) / r12**3 - G * masses[2] * (x1 - x3) / r13**3
    ay1 = -G * masses[1] * (y1 - y2) / r12**3 - G * masses[2] * (y1 - y3) / r13**3
    az1 = -G * masses[1] * (z1 - z2) / r12**3 - G * masses[2] * (z1 - z3) / r13**3
    ax2 = -G * masses[0] * (x2 - x1) / r12**3 - G * masses[2] * (x2 - x3) / r23**3
    ay2 = -G * masses[0] * (y2 - y1) / r12**3 - G * masses[2] * (y2 - y3) / r23**3
    az2 = -G * masses[0] * (z2 - z1) / r12**3 - G * masses[2] * (z2 - z3) / r23**3
    ax3 = -G * masses[0] * (x3 - x1) / r13**3 - G * masses[1] * (x3 - x2) / r23**3
    ay3 = -G * masses[0] * (y3 - y1) / r13**3 - G * masses[1] * (y3 - y2) / r23**3
    az3 = -G * masses[0] * (z3 - z1) / r13**3 - G * masses[1] * (z3 - z2) / r23**3
    
    # Derivadas de las posiciones
    dxdt = [vx1, vy1, vz1, vx2, vy2, vz2, vx3, vy3, vz3]
    # Derivadas de las velocidades
    dvxdt = [ax1, ay1, az1, ax2, ay2, az2, ax3, ay3, az3]
    
    return np.concatenate((dxdt, dvxdt))

# Condiciones iniciales para el punto Lagrangiano L4
def lagrange_L4_conditions():
    r1 = 0  # Tierra en el origen
    r2 = 384400000  # Distancia Tierra-Luna en metros

    # Distancia de los puntos L4 desde los cuerpos principales
    r_L4 = r2  # La distancia es la misma que la distancia Tierra-Luna

    # Ángulo de 60 grados para L4 (en coordenadas polares)
    theta_L4 = np.pi / 3

    state = np.array([r1, 0, 0,   # Posición de la Tierra
                      r2, 0, 0,   # Posición de la Luna
                      r_L4 * np.cos(theta_L4), r_L4 * np.sin(theta_L4), 0,  # Posición L4
                      0, 0, 0,   # Velocidad de la Tierra
                      0, np.sqrt(G * masses[0] / r2), 0,   # Velocidad de la Luna
                      0, np.sqrt(G * masses[0] / r_L4), 0])  # Velocidad del Satélite (L4)
    return state

# Función de condiciones iniciales para el sistema Lagrangiano L5
def lagrange_L5_conditions():
    r1 = 0  # Tierra en el origen
    r2 = 384400000  # Distancia Tierra-Luna en metros

    # Distancia de los puntos L5 desde los cuerpos principales
    r_L5 = r2  # La distancia es la misma que la distancia Tierra-Luna

    # Ángulo de -60 grados para L5 (en coordenadas polares)
    theta_L5 = -np.pi / 3

    state = np.array([r1, 0, 0,   # Posición de la Tierra
                      r2, 0, 0,   # Posición de la Luna
                      r_L5 * np.cos(theta_L5), r_L5 * np.sin(theta_L5), 0,  # Posición L5
                      0, 0, 0,   # Velocidad de la Tierra
                      0, np.sqrt(G * masses[0] / r2), 0,   # Velocidad de la Luna
                      0, np.sqrt(G * masses[0] / r_L5), 0])  # Velocidad del Satélite (L5)
    return state

# Masas de los cuerpos
masses = [5.972e24, 7.348e22, 1e5]  # En kg (Tierra, Luna, satélite)

# Tiempo de simulación (1 año)
t = np.linspace(0, 365*24*3600, 10000)  # Un año en segundos

# Condiciones para el punto Lagrangiano L4:
state_L4 = lagrange_L4_conditions()

# Condiciones para el punto Lagrangiano L4:
state_L5 = lagrange_L5_conditions()


# Resolver las ecuaciones diferenciales para la trayectoria base usando RK45
solution_base = solve_ivp(derivs, (t[0], t[-1]), state_L5, args=(masses,), t_eval=t, method='RK45')

# Perturbar ligeramente la trayectoria base (crear una trayectoria perturbada)
state_perturbed = state_L5.copy()
state_perturbed[6] += 1e3  # Perturbación en la posición del Satélite en x
state_perturbed[7] += 1e3  # Perturbación en la posición del Satélite en y
state_perturbed[8] += 1e3  # Perturbación en la posición del Satélite en z

# Resolver las ecuaciones diferenciales para la trayectoria perturbada usando RK45
solution_perturbed = solve_ivp(derivs, (t[0], t[-1]), state_perturbed, args=(masses,), t_eval=t, method='RK45')

# Función para calcular el ángulo entre los vectores tangentes de las trayectorias base y perturbada
def calculate_angle(v1, v2):
    # Producto punto
    dot_product = np.dot(v1, v2)
    # Normas de los vectores
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    # Calcular el ángulo entre los vectores
    angle = np.arccos(dot_product / (norm_v1 * norm_v2))
    return angle

# Calcular los vectores tangentes para la trayectoria base y perturbada
# Los vectores tangentes son las velocidades de cada cuerpo (derivadas de las posiciones)
tangents_base = np.array([solution_base.y[15], solution_base.y[16], solution_base.y[17]])  # Velocidades de la base
tangents_perturbed = np.array([solution_perturbed.y[15], solution_perturbed.y[16], solution_perturbed.y[17]])  # Velocidades de la perturbada

# Calcular el ángulo θ entre los vectores tangentes de la trayectoria base y perturbada
theta = np.array([calculate_angle(tangents_base[:, i], tangents_perturbed[:, i]) for i in range(len(t))])

# Calcular el ángulo ζ entre las perturbaciones iniciales (esto es más complicado, pero puedes usar las velocidades iniciales)
zeta = np.zeros_like(theta)  # Para simplificar, lo dejamos en cero; se puede calcular de manera similar

# Calcular OMEGNO(t)
OMEGNO_t = 2 * (theta - zeta) / t

# Graficar OMEGNO(t)
plt.plot(t, OMEGNO_t)
plt.xlabel('Tiempo (s)')
plt.ylabel('OMEGNO(t)')
plt.title('Indicador OMEGNO(t) para el problema restringido de los tres cuerpos')
plt.grid(True)
plt.show()
