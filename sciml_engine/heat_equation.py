
import torch

# Inconel 718 material properties
DENSITY = 8190
SPECIFIC_HEAT = 435
THERMAL_CONDUCTIVITY = 11.4


def heat_equation_residual(model, inputs):
    """
    Calculate the heat equation residual.

    inputs: [x, y, z, t]
    model output: predicted temperature
    """

    inputs.requires_grad_(True)

    temperature = model(inputs)

    gradients = torch.autograd.grad(
        temperature,
        inputs,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True
    )[0]

    dT_dt = gradients[:, 3:4]

    d2T_dx2 = torch.autograd.grad(
        gradients[:, 0:1],
        inputs,
        grad_outputs=torch.ones_like(gradients[:, 0:1]),
        create_graph=True
    )[0][:, 0:1]

    d2T_dy2 = torch.autograd.grad(
        gradients[:, 1:2],
        inputs,
        grad_outputs=torch.ones_like(gradients[:, 1:2]),
        create_graph=True
    )[0][:, 1:2]

    d2T_dz2 = torch.autograd.grad(
        gradients[:, 2:3],
        inputs,
        grad_outputs=torch.ones_like(gradients[:, 2:3]),
        create_graph=True
    )[0][:, 2:3]

    thermal_diffusivity = (
        THERMAL_CONDUCTIVITY / (DENSITY * SPECIFIC_HEAT)
    )

    residual = (
        dT_dt
        - thermal_diffusivity * (
            d2T_dx2 + d2T_dy2 + d2T_dz2
        )
    )

    return residual
