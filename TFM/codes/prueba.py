import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Constantes
G = 6.67430e-11  # Constante gravitacional en m^3 kg^-1 s^-2
m1 = 5.972e24    # Masa de la Tierra en kg
m2 = 7.348e22    # Masa de la Luna en kg
MIN_DISTANCE = 1e3  # Distancia mínima para evitar desbordamiento (en metros)
# Masas de los cuerpos
masses = [5.972e24, 7.348e22, 1e5]  # En kg (Tierra, Luna, satélite)

# Función de la dinámica gravitacional
def derivatives(t, state, masses):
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
                      0, np.sqrt(G * m1 / r2), 0,   # Velocidad de la Luna
                      0, np.sqrt(G * m1 / r_L5), 0])  # Velocidad del Satélite (L5)
    return state


# Resolver la ecuación diferencial
def solve_system():
    state = lagrange_L5_conditions()
    t_span = (0, 1000000)  # Tiempo de simulación en segundos
    t_eval = np.linspace(0, 1000000, 10000)  # Puntos de tiempo para la evaluación
    sol = solve_ivp(derivatives, t_span, state, t_eval=t_eval,method='RK45')
    return sol

# Calcular el exponente de Lyapunov
def calculate_lyapunov(sol, perturbation=1e-6):
    # Desplazar ligeramente las condiciones iniciales
    state = lagrange_L5_conditions()
    state_perturbed = state + perturbation * np.random.randn(len(state))
    
    sol_perturbed = solve_ivp(derivatives, (0, 1000000), state_perturbed, t_eval=sol.t,method='RK45')
    
    # Distancia entre las trayectorias
    distances = np.linalg.norm(sol.y[:9, :] - sol_perturbed.y[:9, :], axis=0)
    
    # Exponente de Lyapunov
    lyapunov = np.log(distances) / sol.t
    return lyapunov

# Función principal para ejecutar el cálculo
def main():
    sol = solve_system()
    
    # Graficar las posiciones
    plt.figure()
    plt.plot(sol.y[6], sol.y[7], label="Posición L5")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("Órbita de L5 en el problema restringido de los tres cuerpos")
    plt.grid(True)
    plt.show()

    # Calcular el exponente de Lyapunov
    lyapunov = calculate_lyapunov(sol)
    plt.figure()
    plt.plot(sol.t, lyapunov, label="Exponente de Lyapunov")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Exponente de Lyapunov")
    plt.title("Exponente de Lyapunov para el punto L5")
    plt.grid(True)
    plt.show()



# Ejecutar el cálculo
if __name__ == "__main__":
    main()
