
from sciml_engine.data_generation import (
    generate_collocation_points,
    generate_initial_points,
    generate_boundary_points,
    generate_sensor_points
)

from sciml_engine.data_validation import (
    validate_points,
    validate_initial_points,
    validate_boundary_points
)


def prepare_training_data():
    """Generate and validate all PINN training datasets."""

    print("Generating PINN training data...")

    # Generate training points
    collocation_points = generate_collocation_points()
    initial_points = generate_initial_points()
    boundary_points = generate_boundary_points()
    sensor_points = generate_sensor_points()

    print("Validating generated data...")

    # Validate generated points
    validate_points(collocation_points)
    validate_initial_points(initial_points)
    validate_boundary_points(boundary_points)
    validate_points(sensor_points)

    print("All datasets generated and validated successfully!")

    return {
        "collocation": collocation_points,
        "initial": initial_points,
        "boundary": boundary_points,
        "sensors": sensor_points
    }


if __name__ == "__main__":

    training_data = prepare_training_data()

    print("\nDataset Summary:")

    for name, points in training_data.items():
        print(f"{name}: {points.shape}")
