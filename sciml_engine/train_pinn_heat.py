
import torch
import torch.optim as optim

from pinn_model import PINN
from heat_equation import heat_equation_residual
from loss_functions import (
    physics_loss,
    initial_condition_loss,
    boundary_condition_loss,
    sensor_loss,
    total_loss
)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = PINN().to(device)

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 10

# Sample training data
collocation_points = torch.rand(100, 4).to(device)

initial_points = torch.rand(30, 4).to(device)
initial_points[:, 3] = 0.0
initial_temperature = torch.full(
    (30, 1), 300.0
).to(device)

boundary_points = torch.rand(30, 4).to(device)
boundary_temperature = torch.full(
    (30, 1), 550.0
).to(device)

sensor_points = torch.rand(30, 4).to(device)
sensor_temperature = torch.full(
    (30, 1), 600.0
).to(device)


for epoch in range(epochs):

    optimizer.zero_grad()

    residual = heat_equation_residual(
        model, collocation_points
    )

    loss_p = physics_loss(residual)

    loss_i = initial_condition_loss(
        model, initial_points, initial_temperature
    )

    loss_b = boundary_condition_loss(
        model, boundary_points, boundary_temperature
    )

    loss_s = sensor_loss(
        model, sensor_points, sensor_temperature
    )

    loss = total_loss(loss_p, loss_i, loss_b, loss_s)

    loss.backward()
    optimizer.step()

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Total Loss: {loss.item():.6f}"
    )

print("Training completed!")
