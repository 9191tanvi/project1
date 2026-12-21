
import matplotlib.pyplot as plt


def plot_collocation_points(points):
    """Visualize the spatial distribution of collocation points."""

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        s=8,
        alpha=0.6,
        label="Collocation Points"
    )

    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_zlabel("Z Coordinate")
    ax.set_title("PINN Collocation Point Distribution")

    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_sensor_points(points):
    """Visualize candidate sensor locations in 3D."""

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        color="red",
        s=25,
        label="Sensor Points"
    )

    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_zlabel("Z Coordinate")
    ax.set_title("Candidate Sensor Locations")

    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_boundary_points(points):
    """Visualize the distribution of boundary points in 3D."""

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        s=10,
        alpha=0.6,
        label="Boundary Points"
    )

    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_zlabel("Z Coordinate")
    ax.set_title("PINN Boundary Point Distribution")

    ax.legend()
    plt.tight_layout()
    plt.show()
