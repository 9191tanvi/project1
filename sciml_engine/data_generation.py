
import numpy as np


def generate_collocation_points(n_points=1500, seed=42):
    """Generate interior points for physics-based training."""

    rng = np.random.default_rng(seed)

    points = rng.random((n_points, 4))

    return points


def generate_initial_points(n_points=200, seed=42):
    """Generate points at the initial time t = 0."""

    rng = np.random.default_rng(seed)

    points = rng.random((n_points, 4))
    points[:, 3] = 0.0

    return points


def generate_boundary_points(n_points=200, seed=42):
    """Generate points on the six faces of a unit cuboid."""

    rng = np.random.default_rng(seed)

    points = rng.random((n_points, 4))

    faces = rng.integers(0, 6, size=n_points)

    for i, face in enumerate(faces):
        axis = face // 2
        value = 0.0 if face % 2 == 0 else 1.0

        points[i, axis] = value

    return points


def generate_sensor_points(n_points=80, seed=42):
    """Generate candidate sensor locations and measurement times."""

    rng = np.random.default_rng(seed)

    points = rng.random((n_points, 4))

    return points
