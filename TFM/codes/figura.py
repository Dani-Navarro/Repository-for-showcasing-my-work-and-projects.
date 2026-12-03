import numpy as np
import matplotlib.pyplot as plt

# Definir las masas grandes y la distancia entre ellas
m1 = 5e24  # Masa de la primera estrella (por ejemplo, el Sol)
m2 = 5e24  # Masa de la segunda estrella (por ejemplo, un planeta)
distance = 1.0  # Distancia entre las dos masas (en unidades arbitrarias)

# Calcular las posiciones de las dos masas principales
m1_pos = np.array([-distance/2, 0])
m2_pos = np.array([distance/2, 0])

# L1, L2 y L3 se encuentran a lo largo del eje X
L1_pos = np.array([-distance/2 + 0.2, 0])  # Aproximación de la ubicación de L1
L2_pos = np.array([distance/2 - 0.2, 0])   # Aproximación de la ubicación de L2
L3_pos = np.array([-distance - 0.2, 0])    # Aproximación de la ubicación de L3

# L4 y L5 forman un triángulo equilátero con las dos masas grandes
L4_pos = np.array([distance/4, distance * np.sqrt(3) / 4])  # Aproximación de L4
L5_pos = np.array([distance/4, -distance * np.sqrt(3) / 4])  # Aproximación de L5

# Crear el gráfico
plt.figure(figsize=(8, 8))
plt.scatter([m1_pos[0], m2_pos[0]], [m1_pos[1], m2_pos[1]], color='red', label="Masas grandes", s=100)
plt.scatter([L1_pos[0], L2_pos[0], L3_pos[0], L4_pos[0], L5_pos[0]],
            [L1_pos[1], L2_pos[1], L3_pos[1], L4_pos[1], L5_pos[1]],
            color='blue', label="Puntos de Lagrange", s=100)

# Etiquetas para los puntos de Lagrange
plt.text(L1_pos[0], L1_pos[1], 'L1', fontsize=12, color='black', ha='right')
plt.text(L2_pos[0], L2_pos[1], 'L2', fontsize=12, color='black', ha='right')
plt.text(L3_pos[0], L3_pos[1], 'L3', fontsize=12, color='black', ha='right')
plt.text(L4_pos[0], L4_pos[1], 'L4', fontsize=12, color='black', ha='right')
plt.text(L5_pos[0], L5_pos[1], 'L5', fontsize=12, color='black', ha='right')

# Configurar el gráfico
plt.title("Puntos de Lagrange en el Sistema de dos Cuerpos")
plt.xlabel("Posición X")
plt.ylabel("Posición Y")
plt.axhline(0, color='black',linewidth=0.5)
plt.axvline(0, color='black',linewidth=0.5)
plt.grid(True)
plt.legend()

# Guardar la figura como un archivo
plt.gca().set_aspect('equal', adjustable='box')
plt.savefig("puntos_lagrange.png", dpi=300)  # Guarda la imagen como PNG con alta resolución
