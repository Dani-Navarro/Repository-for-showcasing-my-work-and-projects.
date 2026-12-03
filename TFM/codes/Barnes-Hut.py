import numpy as np
import matplotlib.pyplot as plt

# Constantes
G = 6.67430e-11  # Constante gravitacional

# Clase que representa un cuerpo en el espacio
class Cuerpo:
    def __init__(self, masa, posicion, velocidad):
        self.masa = masa
        self.posicion = np.array(posicion)
        self.velocidad = np.array(velocidad)
        self.aceleracion = np.array([0.0, 0.0])

# Clase para representar el QuadTree
class QuadTree:
    def __init__(self, x_min, x_max, y_min, y_max):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.masa_total = 0
        self.centro_masa = np.array([0.0, 0.0])
        self.cuerpo = None
        self.nw = self.ne = self.sw = self.se = None

    def insertar(self, cuerpo):
        # Si el cuerpo cabe en esta región, lo insertamos
        if self._cabe_en_region(cuerpo.posicion):
            if self.cuerpo is None:
                self.cuerpo = cuerpo
                self.masa_total = cuerpo.masa
                self.centro_masa = cuerpo.posicion * cuerpo.masa
            else:
                # Si ya hay un cuerpo, se divide el cuadrante
                if self.nw is None:
                    self._subdividir()
                # Insertamos el cuerpo en el cuadrante correspondiente
                self._insertar_en_subcuadrante(cuerpo)

    def _cabe_en_region(self, posicion):
        return self.x_min <= posicion[0] <= self.x_max and self.y_min <= posicion[1] <= self.y_max

    def _subdividir(self):
        # Dividimos el cuadrante en 4 subcuadrantes
        x_medio = (self.x_min + self.x_max) / 2
        y_medio = (self.y_min + self.y_max) / 2
        self.nw = QuadTree(self.x_min, x_medio, y_medio, self.y_max)
        self.ne = QuadTree(x_medio, self.x_max, y_medio, self.y_max)
        self.sw = QuadTree(self.x_min, x_medio, self.y_min, y_medio)
        self.se = QuadTree(x_medio, self.x_max, self.y_min, y_medio)
        
        # Reinsertamos el cuerpo anterior en el subcuadrante correspondiente
        self._insertar_en_subcuadrante(self.cuerpo)

    def _insertar_en_subcuadrante(self, cuerpo):
        if self.nw._cabe_en_region(cuerpo.posicion):
            self.nw.insertar(cuerpo)
        elif self.ne._cabe_en_region(cuerpo.posicion):
            self.ne.insertar(cuerpo)
        elif self.sw._cabe_en_region(cuerpo.posicion):
            self.sw.insertar(cuerpo)
        elif self.se._cabe_en_region(cuerpo.posicion):
            self.se.insertar(cuerpo)

    def calcular_aceleracion(self, cuerpo, theta=0.5):
        # Si el cuadrante es lo suficientemente grande, aproximamos la aceleración
        if self.masa_total == 0:
            return np.array([0.0, 0.0])
        
        # Distancia al centro de masa del cuadrante
        r = np.linalg.norm(cuerpo.posicion - self.centro_masa)
        distancia = np.linalg.norm(self.x_max - self.x_min)
        
        if distancia / r < theta or self.nw is None:
            # Usamos la aproximación del centro de masa
            direccion = self.centro_masa - cuerpo.posicion
            magnitud = G * self.masa_total / r**2
            aceleracion = magnitud * direccion / r
            return aceleracion
        else:
            # Recursión en los subcuadrantes
            aceleracion = np.array([0.0, 0.0])
            if self.nw is not None:
                aceleracion += self.nw.calcular_aceleracion(cuerpo, theta)
                aceleracion += self.ne.calcular_aceleracion(cuerpo, theta)
                aceleracion += self.sw.calcular_aceleracion(cuerpo, theta)
                aceleracion += self.se.calcular_aceleracion(cuerpo, theta)
            return aceleracion

# Función para actualizar la simulación de los cuerpos
def actualizar(cuerpos, dt, theta=0.5):
    # Creamos el QuadTree
    qtree = QuadTree(-1.0, 1.0, -1.0, 1.0)
    
    # Insertamos todos los cuerpos en el QuadTree
    for cuerpo in cuerpos:
        qtree.insertar(cuerpo)
    
    # Calculamos las aceleraciones para cada cuerpo y actualizamos las velocidades y posiciones
    for cuerpo in cuerpos:
        aceleracion_total = np.array([0.0, 0.0])
        
        # Calculamos la aceleración de cada cuerpo usando el QuadTree
        aceleracion_total = qtree.calcular_aceleracion(cuerpo, theta)
        
        # Actualizamos la velocidad y posición del cuerpo
        cuerpo.aceleracion = aceleracion_total
        cuerpo.velocidad += aceleracion_total * dt
        cuerpo.posicion += cuerpo.velocidad * dt

# Función para graficar la simulación
def graficar(cuerpos):
    plt.figure(figsize=(8, 8))
    for cuerpo in cuerpos:
        plt.plot(cuerpo.posicion[0], cuerpo.posicion[1], 'o', markersize=6)
    plt.xlim(-1.5, 1.5)
    plt.ylim(-1.5, 1.5)
    plt.show()

# Configuración inicial de los cuerpos
cuerpos = [
    Cuerpo(5.0e24, [0.5, 0.0], [0.0, 1.0]),
    Cuerpo(5.0e24, [-0.5, 0.0], [0.0, -1.0]),
    Cuerpo(5.0e24, [0.0, 0.5], [-1.0, 0.0]),
]

# Simulación
dt = 1e-3
for i in range(1000):
    actualizar(cuerpos, dt)
    if i % 100 == 0:
        graficar(cuerpos)
