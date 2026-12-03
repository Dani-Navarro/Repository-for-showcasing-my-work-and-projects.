import numpy as np
import matplotlib.pyplot as plt

# Constante gravitacional
G = 6.67430e-11

# Clase que representa un cuerpo en el espacio
class Cuerpo:
    def __init__(self, masa, posicion, velocidad):
        self.masa = masa
        self.posicion = np.array(posicion)
        self.velocidad = np.array(velocidad)
        self.aceleracion = np.array([0.0, 0.0])

# Función para calcular la expansión multipolar (simplificada) de las fuerzas
def calcular_fuerzas(cuerpos):
    fuerzas = np.zeros_like([cuerpo.posicion for cuerpo in cuerpos])  # Inicializar fuerzas en cero

    # Expansión multipolar y cálculo de fuerzas entre los pares de cuerpos
    for i in range(3):  # Siempre 3 cuerpos
        for j in range(i + 1, 3):  # Evitar repetir pares
            r = cuerpos[i].posicion - cuerpos[j].posicion
            distancia = np.linalg.norm(r)
            fuerza = G * cuerpos[i].masa * cuerpos[j].masa / distancia**2
            fuerzas[i] += fuerza * r / distancia  # La fuerza sobre el cuerpo i
            fuerzas[j] -= fuerza * r / distancia  # La fuerza sobre el cuerpo j (dirección opuesta)

    return fuerzas

# Función para actualizar la simulación de los cuerpos
def actualizar(cuerpos, dt):
    fuerzas = calcular_fuerzas(cuerpos)
    
    for i in range(3):  # Siempre 3 cuerpos
        # Aceleración es fuerza sobre masa
        cuerpos[i].aceleracion = fuerzas[i] / cuerpos[i].masa
        # Actualizamos la velocidad y posición
        cuerpos[i].velocidad += cuerpos[i].aceleracion * dt
        cuerpos[i].posicion += cuerpos[i].velocidad * dt

# Función para graficar la simulación
def graficar(cuerpos):
    plt.figure(figsize=(8, 8))
    
    # Graficamos las posiciones de los cuerpos
    for cuerpo in cuerpos:
        plt.plot(cuerpo.posicion[0], cuerpo.posicion[1], 'o', markersize=8)
    
    # Establecemos límites del gráfico para que se vean los cuerpos
    plt.xlim(-2, 2)
    plt.ylim(-2, 2)
    
    # Mejoras en el gráfico
    plt.xlabel("Posición X")
    plt.ylabel("Posición Y")
    plt.title("Simulación del Problema de los 3 Cuerpos con FMM Simplificado")
    plt.grid(True)
    
    # Mostrar el gráfico
    plt.show()

# Configuración inicial de los cuerpos (masa, posición, velocidad)
cuerpos = [
    Cuerpo(5.0e24, [0.5, 0.0], [0.0, 0.5]),
    Cuerpo(5.0e24, [-0.5, 0.0], [0.0, -0.5]),
    Cuerpo(5.0e24, [0.0, 0.5], [-0.5, 0.0]),
]

# Parámetros de la simulación
dt = 1e-3  # Paso de tiempo

# Simulación
for i in range(1000):  # 1000 pasos de simulación
    actualizar(cuerpos, dt)
    if i % 100 == 0:  # Graficar cada 100 pasos
        graficar(cuerpos)
