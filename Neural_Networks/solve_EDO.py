import torch
import numpy as np
from torch.autograd import grad
import matplotlib.pyplot as plt

# Hiperparametros para la red neuronal
input_size = 1
hidden_size = 20
output_size = 1

# Creamos la red neuronal
NN = torch.nn.Sequential(torch.nn.Linear(input_size,hidden_size),
                        #  torch.nn.Tanh(),
                        #  torch.nn.Linear(hidden_size,hidden_size),
                         torch.nn.Tanh(),
                         torch.nn.Linear(hidden_size,output_size))

# t = torch.rand([100,1]) #El primer término son los puntos y el segundo las dimensiones a tratar
# t.requires_grad = True #Esto es necesario para que se guarde los valores para las derivadas


def get_ode(t,u, k):

    dudt = grad(u, t, 
                grad_outputs = torch.ones_like(t),
                  create_graph = True)[0] #El tercer término evita que sume las 100 der.
    
    d2udt2 = grad(dudt, t,
                grad_outputs = torch.ones_like(t),
                  create_graph = True)[0] #El tercer término evita que sume las 100 der.
    
    ode = d2udt2 + k * u - 2*dudt

    return dudt, d2udt2, ode

def get_loss(u,NN, ode):

    t0 = torch.tensor([0.0], requires_grad=True)
    u0 = NN(t0)

    dudt0 = grad(u0, t0,
                grad_outputs = torch.ones_like(t0),
                  create_graph = True)[0] #El tercer término evita que sume las 100 der.
    
    loss_function = torch.nn.MSELoss()
    loss = loss_function(ode, torch.zeros_like(ode)) + loss_function(u0, torch.ones_like(u0)) + loss_function(dudt0, torch.zeros_like(dudt0))

    return loss

#Parametros para entrenamiento
N_points = 2000
iterations = 4000
learning_rate = 1e-2
optimizer = torch.optim.Adam(NN.parameters(), lr=learning_rate)

#Parametro fisico
k = np.pi

for i in range(iterations):

    # Cada 100 puntos se genera un nuevo conjunto de puntos
    if i % 100 == 0:
        t = torch.rand([N_points,1]) #El primer término son los puntos y el segundo las dimensiones a tratar
        t.requires_grad = True

    
    optimizer.zero_grad()

    # Evaluamos la funcion en nuestra NN
    u = NN(t)

    # Calculamos los gradientes
    ode = get_ode(t, u, k)[2]

    # Calcula la PDE
    loss = get_loss(u,NN, ode)

    #Calgula el gradiente*J
    loss.backward(retain_graph=True)

    # Calcula el siguiente paso del theta
    optimizer.step()

    if i % 50 == 0:
        print(loss.item())
    


# Validacion de la NN
t_test = torch.linspace(0, 1, 100).reshape([100, 1])
u_test = NN(t_test)

t_test = t_test.detach().numpy()
u_test = u_test.detach().numpy()

fig, ax = plt.subplots()
ax.plot(t_test, u_test)
ax.plot(t_test, np.cos(np.sqrt(k)*t_test), ls = "--")
plt.show()
