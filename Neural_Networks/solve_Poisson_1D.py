import torch
import numpy as np
from torch.autograd import grad
import matplotlib.pyplot as plt

# Hiperparámetros para la red neuronal
input_size = 1
hidden_size = 20
output_size = 1

# Creamos la red neuronal
NN = torch.nn.Sequential(
    torch.nn.Linear(input_size, hidden_size),
    torch.nn.Tanh(),
    # torch.nn.Linear(hidden_size, hidden_size),
    # torch.nn.Tanh(),
    torch.nn.Linear(hidden_size, output_size)
)

def get_ode(t, u, k):
    dudt = grad(u, t, grad_outputs=torch.ones_like(t), create_graph=True)[0]
    d2udt2 = grad(dudt, t, grad_outputs=torch.ones_like(t), create_graph=True)[0]
    ode = d2udt2 - (2 - t**2) * torch.sin(t) - 4 * t * torch.cos(t)
    return dudt, d2udt2, ode

def get_loss(u, NN, ode):
    
    loss_function = torch.nn.MSELoss()
    loss = loss_function(ode, torch.zeros_like(ode))
    return loss

# Parámetros para entrenamiento
N_points = 2000
iterations = 6000
learning_rate = 1e-3
optimizer = torch.optim.Adam(NN.parameters(), lr=learning_rate)

# Lista para almacenar los valores de pérdida
losses = []

# Parámetro físico
k = np.pi

for i in range(iterations):
    if i % 100 == 0:
        t = (3 * np.pi / 2) * torch.rand([N_points, 1]) - (np.pi / 2)
        t.requires_grad = True
    
    optimizer.zero_grad()
    u = -(torch.pi**2 / 4) * (t - torch.pi) / (-3 * torch.pi / 2) + (t + torch.pi / 2) * (t - torch.pi) * NN(t)
    ode = get_ode(t, u, k)[2]
    loss = get_loss(u, NN, ode)
    loss.backward(retain_graph=True)
    optimizer.step()

    # Almacena el valor de pérdida
    losses.append(loss.item())


# Validación de la NN
t_test = torch.linspace(-np.pi/2, np.pi, 100).reshape([100, 1])
u_test = -(torch.pi**2 / 4) * (t_test - torch.pi) / (-3 * torch.pi / 2) + (t_test + torch.pi / 2) * (t_test - torch.pi) * NN(t_test)

t_test = t_test.detach().numpy()
u_test = u_test.detach().numpy()

# Solución real para comparación
u_real = t_test**2 * np.sin(t_test)

# Cálculo de la distancia entre la predicción y la solución real
distances = np.abs(u_test - u_real)

# Graficar resultados
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))

# Primer subplot: evolución de la pérdida con escala logarítmica
ax1.plot(np.log(losses))
ax1.set_title('Log of Loss over Iterations')
ax1.set_xlabel('Iteration')
ax1.set_ylabel('Log(Loss)')

# Segundo subplot: comparación entre la predicción de la NN y la solución real
ax2.plot(t_test, u_test, label='Predicted')
ax2.plot(t_test, u_real, ls='--', label='Expected')
ax2.set_title('Neural Network Prediction vs Real Solution')
ax2.set_xlabel('t')
ax2.set_ylabel('u(t)')
ax2.legend()

# Tercer subplot: distancia entre la predicción y la solución real
ax3.plot(t_test, distances)
ax3.set_title('Distance between Predicted and Real Solution')
ax3.set_xlabel('t')
ax3.set_ylabel('|Predicted - Real|')

plt.tight_layout()
plt.show()


