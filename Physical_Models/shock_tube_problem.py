import numpy as np
import matplotlib.pyplot as plt

# Parámetros
x_max = 20.0  # Longitud del dominio [-x_max/2, x_max/2]
num_cells = 1024  # Número de celdas
dx = x_max / num_cells  # Tamaño de celda
dt = 0.007      # Paso temporal
gamma = 5./3.   # Razón de calores específicos
num_steps = 200 # Número de pasos temporales

# Funciones de presión y energía
def calcular_presion(rho, mom, energy, gamma=5./3.):
    velocidad = mom / rho
    return (gamma - 1) * (energy - 0.5 * rho * velocidad**2)

def calcular_energia(rho, velocidad, presion, gamma=5./3.):
    return presion / (gamma - 1) + 0.5 * rho * velocidad**2

def flujo_custom(u):
    rho, mom, energy = u
    velocidad = mom / rho
    presion = calcular_presion(rho, mom, energy)
    
    flujo = np.array([
        rho * velocidad,
        rho * velocidad**2 + presion,
        velocidad * (energy + presion)
    ])
    
    return flujo

def velocidades_s(u_left, u_right):
    rho_l, mom_l, energy_l = u_left
    rho_r, mom_r, energy_r = u_right

    pressure_l = calcular_presion(rho_l, mom_l, energy_l)
    pressure_r = calcular_presion(rho_r, mom_r, energy_r)

    u_l = mom_l / rho_l
    u_r = mom_r / rho_r

    c_l = np.sqrt(gamma * pressure_l / rho_l)
    c_r = np.sqrt(gamma * pressure_r / rho_r)

    S_L = min(u_l - c_l, u_r - c_r)
    S_R = max(u_l + c_l, u_r + c_r)

    return S_L, S_R

def hlle_flux(u_left, u_right):
    f_left = flujo_custom(u_left)
    f_right = flujo_custom(u_right)

    S_L, S_R = velocidades_s(u_left, u_right)

    if S_L >= 0:
        return f_left
    elif S_R <= 0:
        return f_right
    else:
        return (S_R * f_left - S_L * f_right + S_L * S_R * (u_right - u_left)) / (S_R - S_L)

# Condiciones iniciales
rho_L, v_L, p_L = 1.0, 0.0, 1.0
rho_R, v_R, p_R = 0.125, 0.0, 0.1

E_L = calcular_energia(rho_L, v_L, p_L, gamma)
E_R = calcular_energia(rho_R, v_R, p_R, gamma)

# Construcción de U inicial (estado conservativo [densidad, momentum, energía])
U = np.zeros((3, num_cells))
U[0, :num_cells // 2] = rho_L  # Densidad en la mitad izquierda
U[1, :num_cells // 2] = rho_L * v_L  # Momentum en la mitad izquierda
U[2, :num_cells // 2] = E_L  # Energía en la mitad izquierda

U[0, num_cells // 2:] = rho_R  # Densidad en la mitad derecha
U[1, num_cells // 2:] = rho_R * v_R  # Momentum en la mitad derecha
U[2, num_cells // 2:] = E_R  # Energía en la mitad derecha


## Bucle temporal
for step in range(num_steps):
    U_new = np.copy(U)  # Para almacenar los valores actualizados

    # Calcular flujos en las interfaces
    for i in range(1, num_cells - 1):
        u_left = U[:, i - 1]
        u_right = U[:, i]
        flux = hlle_flux(u_left, u_right)
        
        # Aplicar Godunov en el esquema explícito
        U_new[:, i] = U[:, i] - (dt / dx) * (hlle_flux(U[:, i], U[:, i+1]) - flux)

    # Actualizar el estado para el siguiente paso
    U = np.copy(U_new)


# Cálculo de presión
rho = U[0]
mom = U[1]
veloc = mom/rho
energy = U[2]
pressure = calcular_presion(rho, mom, energy, gamma)


# Crear un vector de posiciones en el dominio
x = np.linspace(-x_max / 2, x_max / 2, num_cells)

# Graficar densidad, momentum y energía al final de la simulación
plt.figure(figsize=(12, 8))

# Densidad
plt.subplot(3, 1, 1)
plt.plot(x, U[0], label="Densidad", color='b')
plt.title("Densidad")
plt.xlabel("Posición")
plt.ylabel("Densidad")
plt.grid(True)

# Velocidad en lugar de Momentum
plt.subplot(3, 1, 2)
plt.plot(x, veloc, label="Velocidad", color='g')
plt.title("Velocidad")
plt.xlabel("Posición")
plt.ylabel("Velocidad")
plt.grid(True)


# Energía
plt.subplot(3, 1, 3)
plt.plot(x, pressure, label="Presión", color='r')
plt.title("Presión")
plt.xlabel("Posición")
plt.ylabel("Presión")
plt.grid(True)

# Ajustar layout
plt.tight_layout()
plt.show()
