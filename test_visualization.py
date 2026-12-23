
print("TEST FILE STARTED")

from sciml_engine.data_generation import (
    generate_collocation_points,
    generate_sensor_points,
    generate_boundary_points
)

from sciml_engine.data_visualization import (
    plot_collocation_points,
    plot_sensor_points,
    plot_boundary_points
)

print("Imports successful!")

collocation = generate_collocation_points()
sensors = generate_sensor_points()
boundary = generate_boundary_points()

print("Collocation:", collocation.shape)
print("Sensors:", sensors.shape)
print("Boundary:", boundary.shape)

print("Opening first graph...")

plot_collocation_points(collocation)

print("Opening second graph...")

plot_sensor_points(sensors)

print("Opening third graph...")

plot_boundary_points(boundary)

print("TEST FILE FINISHED")
