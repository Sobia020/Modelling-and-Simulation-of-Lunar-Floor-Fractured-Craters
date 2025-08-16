# Modelling-and-Simulation-of-Lunar-Floor-Fractured-Craters
This project simulates the evolution of fractures and central uplift in lunar floor-fractured craters (FFCs) using phase-field modeling. The simulations explore how magma intrusion beneath the lunar crust induces cracking and deformation. The work was conducted at **SAC, ISRO** and includes both 2D and 3D simulations, progressively increasing in complexity and realism.

## 📦 Project Structure

```
lunar_ffc_simulation/
├── cases/
│   ├── case_01_basic_elastic/
│   ├── case_02_gaussian_pressure/
│   ├── case_03_early_crack_initiation/
│   ├── case_04_uniform_fracture_pattern/
│   ├── case_05_overfracture_failure/
│   ├── case_06_low_Gc_instability/
│   ├── case_07_tuned_energy_balance/
│   ├── case_08_3D_initial_defects/
│   ├── case_09_no_fracture_zero_u/
│   ├── case_10_full_domain_fracture/
│   ├── case_11_unstable_deformation/
│   ├── case_12_realistic_vitello_fracture/
│   ├── case_13_early_initiation_detection/
│   ├── case_14_cumulative_phi_tuning/
│   ├── case_15_concentric_radial_fractures/
│   ├── case_16_high_pressure_lunar_match/
│   ├── case_17_layered_crust_growth/
│   ├── case_18_uplift_with_symmetric_defects/
│   ├── case_19_regolith_basalt_refined/
│   └── case_20_dynamic_high_pressure/
├── output/                # .xdmf, .pvd files for ParaView
├── mesh_files/            # Optional saved meshes
├── images/                # Screenshots of fracture patterns and uplifts
├── report.pdf             # Final consolidated PDF report
└── README.md              # This file
```

## 🛠 Tools & Libraries

- **FEniCS / FEniCSx**: Finite element analysis
- **UFL (Unified Form Language)**: For variational formulations
- **PETSc**: Solvers for nonlinear systems
- **ParaView**: Visualization of displacement, phase-field (ϕ), von Mises stress
- **NumPy**: Numerical calculations
- **MPI**: For parallel computation (if needed)

##  Objective

To model realistic 3D fracturing and uplift patterns in lunar FFCs using phase-field fracture mechanics under varied pressure loading, defect seeding, and geological assumptions.

##  Summary of Cases

Refer to `report.pdf` for the full 20-case study progression from elastic tests to high-fidelity lunar simulations.


## 🧾 How to Run

```bash
# For a case (e.g., Case 14)
cd cases/case_14_realistic_phi_max
python3 simulate.py
```

Outputs will be saved in `/output/case_14/` including:
- `displacement.pvd`
- `phi.pvd`
- `phi_max.pvd`
- `von_mises_stress.pvd`

## 🔍 Visualizing Results in ParaView

1. Open `.pvd` or `.xdmf` files in **ParaView**
2. Use **Warp By Vector** to visualize displacement
3. Use **Threshold** filter on `ϕ` or `phi_max` to isolate fracture zones
4. Animate over 100 timesteps for fracture evolution

## 📊 Key Parameters

| Parameter         | Value                      |
|-------------------|----------------------------|
| Domain size       | 50 km × 50 km × 10 km      |
| Mesh resolution   | 80×80×16 or 100×100×20     |
| E (Regolith)      | 5 GPa                      |
| E (Basalt)        | 50 GPa                     |
| Gc (Regolith)     | 500 – 9000 J/m²            |
| Gc (Basalt)       | up to 200,000 J/m²         |
| Length scale l₀   | 500 – 1250 m               |
| Pressure range    | 5 MPa – 75 MPa             |
| Time steps        | 100 (Δt = 0.005)           |

## 📚 References

- Jozwiak et al. (2012), *JGR Planets* – Floor-fractured craters classification
- Thorey et al. (2014), *JGR Planets* – Dynamics of crater-centered intrusion
- Walwer et al. (2021), *PEPI* – Magma ascent and floor uplift modeling
- Xia et al. (2022), *Remote Sensing* – Phase field model of crater floor uplift
- FEniCSx documentation: https://docs.fenicsproject.org

(Full list available in report bibliography)

## 🧠 Author

**Sobia Raza**  
Intern, SAC-ISRO  
Simulation of Floor-Fractured Craters Using Phase-Field Modeling  
Email: [sobiaraza48@gmail.com]
