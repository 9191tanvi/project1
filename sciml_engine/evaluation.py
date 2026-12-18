
import torch


def predict_temperature(model, inputs, device):
    """
    Predict temperature using the trained PINN model.

    Inputs:
        model: Trained PINN model
        inputs: Spatial coordinates and time [x, y, z, t]
        device: CPU or CUDA

    Returns:
        Predicted temperature values
    """

    model.eval()
    inputs = inputs.to(device)

    with torch.no_grad():
        predictions = model(inputs)

    return predictions


def calculate_mse(predictions, actual_values):
    """
    Calculate Mean Squared Error.
    """

    mse = torch.mean(
        (predictions - actual_values) ** 2
    )

    return mse.item()


def calculate_mae(predictions, actual_values):
    """
    Calculate Mean Absolute Error.
    """

    mae = torch.mean(
        torch.abs(predictions - actual_values)
    )

    return mae.item()


def evaluate_model(model, inputs, actual_values, device):
    """
    Evaluate model predictions using MSE and MAE.
    """

    predictions = predict_temperature(
        model, inputs, device
    )

    actual_values = actual_values.to(device)

    mse = calculate_mse(
        predictions, actual_values
    )

    mae = calculate_mae(
        predictions, actual_values
    )

    results = {
        "MSE": mse,
        "MAE": mae
    }

    return results
