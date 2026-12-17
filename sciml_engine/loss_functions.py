
import torch


def physics_loss(residual):
    """Measures violation of the governing heat equation."""
    return torch.mean(residual ** 2)


def initial_condition_loss(model, inputs, actual_temperature):
    """Ensures the model learns the initial temperature."""
    predicted_temperature = model(inputs)
    return torch.mean(
        (predicted_temperature - actual_temperature) ** 2
    )


def boundary_condition_loss(model, inputs, boundary_temperature):
    """Ensures the model follows boundary temperatures."""
    predicted_temperature = model(inputs)
    return torch.mean(
        (predicted_temperature - boundary_temperature) ** 2
    )


def sensor_loss(model, inputs, measured_temperature):
    """Compares predictions with sensor measurements."""
    predicted_temperature = model(inputs)
    return torch.mean(
        (predicted_temperature - measured_temperature) ** 2
    )


def total_loss(
    loss_physics,
    loss_initial,
    loss_boundary,
    loss_sensor,
    lambda_physics=1.0,
    lambda_initial=1.0,
    lambda_boundary=1.0,
    lambda_sensor=1.0
):
    """Combines all PINN loss components."""

    return (
        lambda_physics * loss_physics
        + lambda_initial * loss_initial
        + lambda_boundary * loss_boundary
        + lambda_sensor * loss_sensor
    )
