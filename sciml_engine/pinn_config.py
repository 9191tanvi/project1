
# AeroTwin: PINN Configuration
# Week 1 - Mathematical Modeling

# Material properties: Inconel 718
DENSITY = 8190          # kg/m3
SPECIFIC_HEAT = 435     # J/(kg K)
THERMAL_CONDUCTIVITY = 11.4  # W/(m K)

# Temperature boundary conditions
AMBIENT_TEMPERATURE = 300       # Kelvin
HOT_EDGE_TEMPERATURE = 1250     # Kelvin
COOLING_TEMPERATURE = 550       # Kelvin

# Neural network configuration
INPUT_FEATURES = 4
OUTPUT_FEATURES = 1
HIDDEN_LAYERS = [64, 64, 64]
ACTIVATION = "Tanh"

# Training configuration
LEARNING_RATE = 0.001
EPOCHS = 500
COLLOCATION_POINTS = 1500
SENSOR_POINTS = 80
