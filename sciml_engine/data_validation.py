
import numpy as np


def validate_points(points):
    """Check whether input points have valid dimensions and values."""

    points = np.asarray(points)

    if points.ndim != 2:
        raise ValueError("Points must be a 2D array.")

    if points.shape[1] != 4:
        raise ValueError("Each point must contain x, y, z and t.")

    if not np.all(np.isfinite(points)):
        raise ValueError("Points contain invalid values.")

    if np.any(points < 0) or np.any(points > 1):
        raise ValueError("Points must be between 0 and 1.")

    return True


def validate_initial_points(points):
    """Check whether all initial points have time equal to zero."""

    validate_points(points)

    if not np.all(points[:, 3] == 0):
        raise ValueError("Initial points must have t = 0.")

    return True


def validate_boundary_points(points):
    """Check whether points lie on at least one domain boundary."""

    validate_points(points)

    boundary_mask = (
        np.isclose(points[:, 0], 0) |
        np.isclose(points[:, 0], 1) |
        np.isclose(points[:, 1], 0) |
        np.isclose(points[:, 1], 1) |
        np.isclose(points[:, 2], 0) |
        np.isclose(points[:, 2], 1)
    )

    if not np.all(boundary_mask):
        raise ValueError("Some points are not on the boundary.")

    return True
