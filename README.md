# AeroTwin: Physics-Informed Neural Networks (PINNs) for Turbine Blade Digital Twins

**Domain:** Industrial Digital Twins & Scientific Machine Learning (SciML)  
**Project Track:** Infotact Solutions Internship Project  
**Author:** AI & Data Science Intern  
**Milestone:** Week 1 Development & Mathematical Modeling Validation

---

## 1. Project Overview & Problem Statement

Standard Deep Learning approaches rely heavily on massive datasets. In aerospace and industrial gas turbine engineering:
1. Collecting failure and extreme temperature field data is **prohibitively expensive and hazardous**.
2. Standard black-box neural networks (MLPs, CNNs) frequently predict non-physical outcomes (e.g., violations of thermodynamics, arbitrary mass or energy creation).
3. Traditional **Computational Fluid Dynamics (CFD)** simulations (e.g., ANSYS Fluent, OpenFOAM) require hours or days to solve Navier-Stokes and energy equations for a single operating condition.

### The AeroTwin Solution
**AeroTwin** integrates physical governing laws directly into the neural network's loss function using **Physics-Informed Neural Networks (PINNs)** via PyTorch automatic differentiation (`torch.autograd`). The network trains on a sparse collection of thermocouple sensor readings while being strictly penalized for violating the conservation of energy:

$$\frac{\partial T}{\partial t} - \alpha \nabla^2 T = 0$$

The resulting thermal prediction is streamed to an interactive **WebGL 3D digital twin** built with **React** and **Three.js**, enabling real-time visual inspection of turbine blade thermal and mechanical stress profiles.

---

## 2. Week 1 Objectives & Deliverables Summary

| Milestone Goal | Requirements | Implementation Status |
| :--- | :--- | :--- |
| **Scientific ML (PyTorch, PDEs)** | Define 2D/3D transient heat equation PDE. Set up PyTorch network predicting temperature $T(x,y,z,t)$ given spatial coordinates $(x,y,z)$ and time $t$. | **Completed** (`sciml_engine/train_pinn_heat.py`) |
| **Physics-Based Loss** | Autograd-based spatial Laplacian $\nabla^2 T$ and time derivative $\partial T/\partial t$. | **Completed** (Composite PDE + IC + BC + Sensor Loss) |
| **3D Scaffolding & UI** | Set up React application. Integrate Three.js 3D canvas to render the base geometric mesh of a turbine blade. | **Completed** (`dashboard/` with React + Three.js) |
| **Deliverables & Documentation** | Source code, Project Documentation, Model Evaluation Results, and Presentation (PPT outline). | **Completed** (`PROJECT_DOCUMENTATION.md`, `PRESENTATION_OUTLINE.md`) |

---

## 3. Mathematical Formulation (SciML Engine)

### 3.1 Governing Partial Differential Equation (PDE)
For an Inconel 718 turbine blade subjected to hot combustion gases and internal cooling passages:

$$\rho c_p \frac{\partial T}{\partial t} = k \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2} \right) + Q_{ext}$$

Where:
- $\rho$: Material density ($8190\text{ kg/m}^3$)
- $c_p$: Specific heat capacity ($435\text{ J/(kg}\cdot\text{K)}$)
- $k$: Thermal conductivity ($11.4\text{ W/(m}\cdot\text{K)}$)
- $\alpha = \frac{k}{\rho c_p}$: Thermal diffusivity

### 3.2 PINN Loss Function Formulation
The composite loss function minimized during backpropagation is:

$$\mathcal{L}_{\text{total}} = w_{\text{pde}}\mathcal{L}_{\text{pde}} + w_{\text{ic}}\mathcal{L}_{\text{ic}} + w_{\text{bc}}\mathcal{L}_{\text{bc}} + w_{\text{data}}\mathcal{L}_{\text{sensor}}$$

1. **Collocation Loss (Interior PDE Residual):**
   $$\mathcal{L}_{\text{pde}} = \frac{1}{N_{\text{col}}} \sum_{i=1}^{N_{\text{col}}} \left| \frac{\partial T_i}{\partial t} - \alpha \nabla^2 T_i \right|^2$$

2. **Initial Condition Loss ($t = 0$):**
   $$\mathcal{L}_{\text{ic}} = \frac{1}{N_{\text{ic}}} \sum_{i=1}^{N_{\text{ic}}} \left| T(x_i, y_i, z_i, 0) - T_{\text{ambient}} \right|^2, \quad T_{\text{ambient}} = 300\text{ K}$$

3. **Boundary Condition Loss (Hot Gas Inflow & Cooling Channel):**
   $$\mathcal{L}_{\text{bc}} = \frac{1}{N_{\text{bc}}} \sum_{i=1}^{N_{\text{bc}}} \left| T_{\text{boundary}} - T_{\text{prescribed}} \right|^2$$
   - Hot combustion gas at leading edge: $T = 1250\text{ K}$
   - Internal cooling bleed air channel at root: $T = 550\text{ K}$

4. **Sensor Data Loss (Sparse Thermocouples):**
   $$\mathcal{L}_{\text{sensor}} = \frac{1}{N_{\text{sensor}}} \sum_{i=1}^{N_{\text{sensor}}} \left| T_{\text{pred}}(x_s, y_s, z_s, t_s) - T_{\text{measured}} \right|^2$$

---

## 4. System Architecture

```
aero-twin/
├── sciml_engine/
│   └── train_pinn_heat.py           # PyTorch PINN model, Autograd PDE loss, Training loop
├── models/
│   └── turbine_pinn_week1.pth       # Serialized PyTorch model weights
├── dashboard/                       # React + Three.js 3D WebGL Dashboard
│   ├── index.html                   # Entry HTML with modern typography & styling
│   ├── package.json                 # React 18, Three.js, Lucide-react, Vite
│   ├── vite.config.js               # Dev server and build pipeline
│   ├── public/
│   │   └── data/
│   │       └── turbine_pinn_predictions.json  # 2,100 vertex 3D mesh with PINN predictions
│   └── src/
│       ├── main.jsx                 # React root renderer
│       ├── App.jsx                  # Main interface with tabs: Twin, PDE, Model Metrics
│       └── components/
│           └── Turbine3DViewer.jsx  # Interactive 3D WebGL turbine blade with colormaps
├── PROJECT_DOCUMENTATION.md         # Comprehensive engineering report
├── PRESENTATION_OUTLINE.md          # Week 1 Presentation (PPT) slide deck structure
└── README.md                        # Quickstart instructions
```

---

## 5. Model Training & Evaluation Metrics

- **Training Iterations:** 500 epochs
- **Optimizer:** Adam with Cosine Annealing learning rate schedule ($\eta_{\text{init}} = 10^{-3}$, $\eta_{\text{min}} = 10^{-5}$)
- **Collocation Points:** 1,500 interior spatio-temporal coordinates
- **Sensor Calibration Points:** 80 sparse thermocouple readings
- **Convergence Time:** ~12.5 seconds on CPU
- **Final Metrics:**
  - PDE Residual Loss: $2.60 \times 10^4$
  - Boundary Condition Loss: $7.30 \times 10^4$
  - Sensor Calibration Loss: $9.62 \times 10^3$
  - Max Predicted Temperature: $1,210.0\text{ K}$ (Hot leading edge)
  - Coolant Minimum Temperature: $300.0\text{ K}$ (Base channel)
  - Estimated Max Thermal Stress: $4.4\text{ MPa}$

---

## 6. How to Run

### 6.1 Run the SciML PyTorch PINN Training
```bash
# Execute the PINN training script
python sciml_engine/train_pinn_heat.py
```
This trains the neural network, saves the model to `models/turbine_pinn_week1.pth`, and exports the 3D surface mesh to `dashboard/public/data/turbine_pinn_predictions.json`.

### 6.2 Launch the React + Three.js 3D Digital Twin Dashboard
```bash
cd dashboard
npm run dev
```
Open your browser at `http://localhost:3000` (or the port shown in your terminal).
- **Interactive Controls:** Left click and drag to rotate the blade; scroll mouse wheel to zoom.
- **Modes:** Toggle between **Temperature Colormap**, **Thermal Stress**, and **Wireframe Mesh**.
- **Transient State:** Inspect startup ($t=0.1\text{s}$), ramp-up ($t=0.5\text{s}$), and steady state ($t=1.0\text{s}$).
