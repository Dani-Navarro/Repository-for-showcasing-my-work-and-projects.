import numpy as np
import time

def direct_nbody(positions, masses, N):
    G = 6.67430e-11
    forces = np.zeros_like(positions)

    for i in range(N):
        for j in range(i+1, N):
            r = positions[i] - positions[j]
            distance = np.linalg.norm(r)
            force = G * masses[i] * masses[j] / distance**2
            forces[i] += force * r / distance
            forces[j] -= force * r / distance
    return forces

def runge_kutta(positions, velocities, masses, N, dt):
    G = 6.67430e-11
    forces = np.zeros_like(positions)

    # Compute the initial forces
    forces = direct_nbody(positions, masses, N)

    #Runge-Kutta integration step
    k1 = dt * forces / masses[:,None]
    k2 = dt * (forces +k1 / 2) / masses[:,None]
    k3 = dt * (forces +k2 / 2) / masses[:,None]
    k4 = dt * (forces +k3) / masses[:,None]

    # Update the positions and velocities
    new_positions = positions + (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return new_positions

positions = np.random.rand(3, 3)
velocities = np.random.rand(3, 3)
masses = np.random.rand(3) * 1e10


# Medir el tiempo del directo
start_time = time.time()
forces_direct = direct_nbody(positions, masses, 3)
end_time = time.time()

print("Direct N-Body Forces:", forces_direct)
print(f"Tiempo de ejecución: {end_time - start_time:.6f} segundos")

# Medir el tiempo de Runge-Kutta
start_time = time.time()
positions_rk = runge_kutta(positions,velocities, masses, 3, 0.1)
end_time = time.time()

print("Posiciones Runge-Kutta:", positions_rk)
print(f"Tiempo de ejecución: {end_time - start_time:.6f} segundos")
