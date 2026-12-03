import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Constantes físicas
G = 6.67430e-11  # Constante gravitacional en m^3 kg^-1 s^-2

# Definir las ecuaciones del movimiento
def derivs(state, t, masses):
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

# 1. Condiciones iniciales para el punto L4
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


# Masas de los cuerpos: Tierra, Luna y un satélite (o tercer cuerpo)
masses = [5.972e24, 7.348e22, 1e5]  # En kg (Tierra, Luna, satélite)

# Tiempo de simulación (1 año)
t = np.linspace(0, 365*24*3600, 20000)  # Un año en segundos (aumenté el número de puntos para mayor detalle)

# Condiciones iniciales para el punto L4:
state_L5 = lagrange_L5_conditions()
#state_L4[6] += 1e3  # Perturbación pequeña en la posición x del satélite

# Resolver las ecuaciones diferenciales
solution = odeint(derivs, state_L5 , t, args=(masses,))

# Extraer las posiciones de los cuerpos
x1, y1, z1 = solution[:, 0], solution[:, 1], solution[:, 2]
x2, y2, z2 = solution[:, 3], solution[:, 4], solution[:, 5]
x3, y3, z3 = solution[:, 6], solution[:, 7], solution[:, 8]

# Crear la animación
fig, ax = plt.subplots(figsize=(8,8))

def update(frame):
    ax.clear()
    #ax.plot(x1[:frame], y1[:frame], label="Tierra", color='blue')
    #ax.plot(x2[:frame], y2[:frame], label="Luna", color='green')
    ax.plot(x3[:frame], y3[:frame], label="Satélite", color='red')

    # Ajuste del límite de la caja
    ax.set_xlim(-8e8, 8e8)  # Aumento del rango de X
    ax.set_ylim(-8e8, 8e8)  # Aumento del rango de Y

    ax.set_xlabel("Posición X (m)")
    ax.set_ylabel("Posición Y (m)")
    ax.set_title("Animación de la órbita en el punto L4")
    ax.legend()
    ax.grid(True)

# Aumentar la duración de la animación (más frames)
ani = FuncAnimation(fig, update, frames=len(t/4), interval=30, repeat=False)

plt.show()
