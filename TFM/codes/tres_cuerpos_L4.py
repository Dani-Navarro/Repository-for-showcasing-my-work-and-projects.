import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class particle:
    # Butcher table for Nystrom method
    c = [1/3, 2/5, 1, 2/3, 4/5]
    b = [23/192, 0, 125/192, 0, -27/64, 125/192]
    a = [[1/3], [4/25, 6/25], [1/4, -3, 15/4], [2/27, 10/9, -50/81, 8/81], [2/25, 12/25, 2/15, 8/75]]
    
    def __init__(self, mass, position, velocity):
        self._m = mass
        self._p = position
        self._v = velocity

    def getMass(self):
        return self._m

    def getPosition(self):
        return self._p

    def getVelocity(self):
        return self._v

    def getDirector(self,q):
        return np.array([self._p[0] - q._p[0], self._p[1] - q._p[1]])

    def getNormSquared(self,q):
        director = particle.getDirector(self,q)
        return director[0]**2 + director[1]**2

    @staticmethod
    def getNormDirector(director):
        return np.sqrt(director[0]**2 + director[1]**2)

    def getNorm(self,q):
        return np.sqrt(particle.getNormSquared(self,q))

    def getQuotient(self,q): # r12/|r12|**2
        director = particle.getDirector(self,q)
        return director/particle.getNormDirector(director)**3

    def getUnitary(self,q):
        director = particle.getDirector(self,q)
        return director/particle.getNormDirector(director)

    def nystromStep(self,f,h,args):
        y = np.concatenate((self._p,self._v))
        k1 = f(y,args)
        k2_sum = particle.a[0][0]*k1
        k2 = f(y + k2_sum * h,args)
        k3_sum = particle.a[1][0]*k1 + particle.a[1][1]*k2
        k3 = f(y + k3_sum * h,args)
        k4_sum = particle.a[2][0]*k1 + particle.a[2][1]*k2 + particle.a[2][2]*k3
        k4 = f(y + k4_sum * h,args)
        k5_sum = particle.a[3][0]*k1 + particle.a[3][1]*k2 + particle.a[3][2]*k3 + particle.a[3][3]*k4
        k5 = f(y + k5_sum * h,args)
        k6_sum = particle.a[4][0]*k1 + particle.a[4][1]*k2 + particle.a[4][2]*k3 + particle.a[4][3]*k4
        k6 = f(y + k6_sum * h,args)

        nystrom_sum = particle.b[0]*k1 + particle.b[2]*k3 + particle.b[4]*k5 + particle.b[5]*k6

        ynew =  y + h * nystrom_sum
        self._p = ynew[:2]
        self._v = ynew[2:]
        return ynew


G = 1
m = [5, 3, 6]  # Las tres masas

# Posición y velocidad de las partículas
c0 = [np.array([1, 0]), np.array([1, 0])]  # Partícula 0
c1 = [np.array([-1, 1]), np.array([-2, 1])]  # Partícula 1
c2 = [np.array([2, 3]), np.array([0.3, 0.2])]  # Partícula 2 (en L4)

p0 = particle(m[0], c0[0], c0[1])
p1 = particle(m[1], c1[0], c1[1])
p2 = particle(m[2], c2[0], c2[1])

num_points = 2000
tpoints = np.linspace(0, 10, num_points)
h = tpoints[1] - tpoints[0]

ypoints0 = np.zeros((num_points, 4))
ypoints1 = np.zeros((num_points, 4))
ypoints2 = np.zeros((num_points, 4))
ypoints2_perturbed = np.zeros((num_points, 4))  # Trayectoria de la partícula perturbada

# Asignar las posiciones y velocidades iniciales
ypoints0[0] = np.concatenate((p0.getPosition(), p0.getVelocity()))
ypoints1[0] = np.concatenate((p1.getPosition(), p1.getVelocity()))
ypoints2[0] = np.concatenate((p2.getPosition(), p2.getVelocity()))

# Crear la perturbación: ligera modificación en la posición de la partícula 2 (L4)
ypoints2_perturbed[0] = np.concatenate((p2.getPosition(), p2.getVelocity()))
ypoints2_perturbed[0][0] += 1e-3  # Perturbar la posición en x de la partícula 2

def f(y, args):
    x1 = y[1]
    y1 = y[3]
    [x2, y2] = -G * (args[0] + args[1])  # Fuerza gravitacional

    return np.array([x1, y1, x2, y2])

def getArgs(p0, p1, p2):
    quot01 = p0.getQuotient(p1)
    quot02 = p0.getQuotient(p2)
    quot12 = p1.getQuotient(p2)

    norm01 = quot01 * m[1]
    norm02 = quot02 * m[2]
    norm12 = quot12 * m[2]

    norm10 = -quot01 * m[0]
    norm20 = -quot02 * m[0]
    norm21 = -quot12 * m[1]
    return [norm01, norm02, norm12, norm10, norm20, norm21]


fig, ax = plt.subplots()

def update(frame):
    ax.clear()
    args = getArgs(p0, p1, p2)
    args0 = args[0:2]
    args1 = args[2:4]
    args2 = args[4:6]

    i = frame
    ypoints0[i + 1] = p0.nystromStep(f, h, args0)
    ypoints1[i + 1] = p1.nystromStep(f, h, args1)
    ypoints2[i + 1] = p2.nystromStep(f, h, args2)
    ypoints2_perturbed[i + 1] = p2.nystromStep(f, h, args2)  # Calculando la trayectoría de la partícula perturbada

    # Graficar las trayectorias de las partículas
    ax.plot(ypoints0[:, 0], ypoints0[:, 1], label='P0 (Original)', color='blue', marker='o')
    ax.plot(ypoints1[:, 0], ypoints1[:, 1], label='P1', marker='o')
    ax.plot(ypoints2[:, 0], ypoints2[:, 1], label='P2 (Original)', color='green', marker='o')

    # Graficar la trayectoría de la partícula 2 perturbada
    ax.plot(ypoints2_perturbed[:, 0], ypoints2_perturbed[:, 1], label='P2 (Perturbed)', linestyle='dashed', color='red', marker='x')

    ax.legend(loc='upper right')
    ax.set_xlabel("Posición X")
    ax.set_ylabel("Posición Y")
    ax.set_title("Trayectorias Originales y Perturbadas")
    ax.grid(True)

    return ax

ani = FuncAnimation(fig, update, frames=num_points, interval=50, repeat=False)
plt.show()
