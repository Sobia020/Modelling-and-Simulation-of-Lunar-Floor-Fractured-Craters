import numpy as np
import dolfinx
from dolfinx import fem, mesh, io
from dolfinx.fem import Function, FunctionSpace, dirichletbc, Constant, Expression
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
import ufl
from petsc4py.PETSc import ScalarType
from datetime import datetime
import sys
import os
import shutil
from mpi4py import MPI  # Import MPI from mpi4py

# Single-rank setup
rank = 0

# Check DOLFINx version
print(f"DOLFINx version: {dolfinx.__version__} on rank {rank}")

# Function to print with timestamp
def print_with_timestamp(message):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] Rank {rank}: {message}", flush=True)

# Start of simulation
print_with_timestamp("Starting simulation for Humboldt crater...")

# Reference scales for Humboldt (207 km diameter)
L_ref = 207e3  # 207 km
E_ref = 50e9   # 50 GPa (basalt baseline)
rho_ref = 2700  # kg/m^3 (lunar crust density)

# Domain dimensions (non-dimensional)
L_x, L_y, L_z = 1.0, 1.0, 0.2  # 207 km x 207 km x 41.4 km
nx, ny, nz = 20, 20, 4  # Reduced mesh size for testing
# nx, ny, nz = 100, 100, 20  # Uncomment for original size after debugging

# Create a flat box mesh with adaptive refinement at center and rille zones
print_with_timestamp("Creating flat box mesh...")
domain = mesh.create_box(comm=MPI.COMM_WORLD,
                         points=[np.array([-L_x/2, -L_y/2, 0.0]), np.array([L_x/2, L_y/2, L_z])],
                         n=[nx, ny, nz], cell_type=mesh.CellType.tetrahedron)
domain.topology.create_entities(1)  # Initialize edges
cell_markers = mesh.locate_entities(domain, domain.topology.dim,
                                    lambda x: np.logical_or(np.sqrt(x[0]**2 + x[1]**2) < 0.02,
                                                           np.abs(np.sqrt(x[0]**2 + x[1]**2) - 0.4) < 0.05))
refined_domain, _, _ = mesh.refine(domain, cell_markers)
print_with_timestamp("Flat box mesh with central and rille refinement created.")

# Function spaces
print_with_timestamp("Creating function spaces...")
V_u = fem.functionspace(refined_domain, ("P", 1, (refined_domain.geometry.dim,)))  # Displacement
V_phi = fem.functionspace(refined_domain, ("P", 1))  # Phase-field
V_sigma = fem.functionspace(refined_domain, ("P", 1, (3, 3)))  # Stress tensor
V_scalar = fem.functionspace(refined_domain, ("P", 1))  # For spatially varying properties
print_with_timestamp("Function spaces created.")

# Define functions
print_with_timestamp("Defining functions...")
u = Function(V_u, name="Displacement")
u_n = Function(V_u)
u_nm1 = Function(V_u)  # Previous time step for dynamic
phi = Function(V_phi, name="PhaseField")
phi_max = Function(V_phi, name="CumulativePhaseField")
fracture_history = Function(V_phi, name="FractureHistory")
sigma = Function(V_sigma, name="Stress")
phi_n = Function(V_phi)
Gc = Function(V_scalar, name="FractureToughness")
E = Function(V_scalar, name="YoungsModulus")
lambda_ = Function(V_scalar, name="LameLambda")
mu = Function(V_scalar, name="LameMu")
rho = Function(V_scalar, name="Density")  # For dynamic model
print_with_timestamp("Functions defined.")

# Set initial displacement and velocity
def initial_displacement(x):
    return np.stack([np.zeros_like(x[0]), np.zeros_like(x[1]), np.zeros_like(x[2])])
u.interpolate(initial_displacement)
u_n.x.array[:] = u.x.array
u_nm1.x.array[:] = u.x.array

# Material parameters (non-dimensional)
nu = 0.25
l0 = 1000 / L_ref  # 1000 m characteristic length
epsilon = 1e-3
rho_val = rho_ref / (E_ref / L_ref)  # Non-dimensional density

# Spatially varying material properties for Humboldt
def youngs_modulus(x):
    print_with_timestamp(f"Evaluating youngs_modulus at x={x[:2,:]}...")
    E_peak = 1.2  # Plagioclase-rich central peak (60 GPa)
    E_bulk = 1.0  # Olivine-rich crust (50 GPa)
    E_regolith = 0.1  # Regolith near walls (5 GPa)
    r = np.sqrt(x[0]**2 + x[1]**2)
    z = x[2]
    result = np.where(r < 0.02 and z > 0.15, E_peak,  # Central peak
                     np.where(z > 0.18 or r > 0.45, E_regolith,  # Regolith near surface/walls
                              E_bulk))
    print_with_timestamp(f"youngs_modulus result shape={result.shape}, value={result[:5]}")
    return result

def fracture_toughness(x):
    print_with_timestamp(f"Evaluating fracture_toughness at x={x[:2,:]}...")
    Gc_peak = 220000 / (E_ref * L_ref)  # 220,000 J/m^2 (plagioclase)
    Gc_bulk = 200000 / (E_ref * L_ref)  # 200,000 J/m^2 (olivine)
    Gc_regolith = 9000 / (E_ref * L_ref)  # 9000 J/m^2 (regolith)
    r = np.sqrt(x[0]**2 + x[1]**2)
    z = x[2]
    result = np.where(r < 0.02 and z > 0.15, Gc_peak,  # Central peak
                     np.where(z > 0.18 or r > 0.45, Gc_regolith,  # Regolith
                              Gc_bulk))
    print_with_timestamp(f"fracture_toughness result shape={result.shape}, value={result[:5]}")
    return result

def density(x):
    print_with_timestamp(f"Evaluating density at x={x[:2,:]}...")
    result = rho_val * np.ones_like(x[0])
    print_with_timestamp(f"density result shape={result.shape}, value={result[:5]}")
    return result

# Interpolate material properties
print_with_timestamp("Interpolating material properties...")
E.interpolate(lambda x: youngs_modulus(x))
print_with_timestamp("E interpolation completed.")
Gc.interpolate(lambda x: fracture_toughness(x))
print_with_timestamp("Gc interpolation completed.")
rho.interpolate(lambda x: density(x))
print_with_timestamp("rho interpolation completed.")

# Define Lame parameters
print_with_timestamp("Preparing lambda_ expression...")
lambda_expr = fem.Function(V_scalar)
lambda_ufl = E * nu / ((1 + nu) * (1 - 2 * nu))
lambda_expr.interpolate(lambda x: np.full(x.shape[1], float(lambda_ufl)))
print_with_timestamp("Lambda_ interpolation completed.")
lambda_.x.array[:] = lambda_expr.x.array
print_with_timestamp("lambda_ expression defined and interpolated.")
print_with_timestamp("Preparing mu expression...")
mu_expr = fem.Function(V_scalar)
mu_ufl = E / (2 * (1 + nu))
mu_expr.interpolate(lambda x: np.full(x.shape[1], float(mu_ufl)))
print_with_timestamp("Mu interpolation completed.")
mu.x.array[:] = mu_expr.x.array
print_with_timestamp("mu expression defined and interpolated.")

# Fallback to constant values if interpolation fails
try:
    lambda_.x.array[:] = lambda_expr.x.array
    mu.x.array[:] = mu_expr.x.array
except Exception as e:
    print_with_timestamp(f"Interpolation failed, using constant fallback: {str(e)}")
    lambda_ = Constant(refined_domain, 0.5)
    mu = Constant(refined_domain, 0.333)

print_with_timestamp("Material properties set.")
print_with_timestamp(f"Material parameters: nu={nu:.3f}, l0={l0:.3e}, epsilon={epsilon:.3e}, rho={rho_val:.3e}")

# Initial phase-field with defects for Humboldt fracture patterns
def initial_phase_field(x):
    r = np.sqrt(x[0]**2 + x[1]**2)
    z = x[2]
    # Central peak defect
    phi_central = 0.3 * np.exp(- (r**2) / (2 * 0.02**2)) * np.exp(- ((z - 0.18)**2) / (2 * 0.01**2))
    # Concentric rille defect (near walls, r ~ 0.4-0.5)
    phi_rille = 0.2 * np.exp(- ((r - 0.45)**2) / (2 * 0.05**2)) * np.exp(- ((z - 0.15)**2) / (2 * 0.02**2))
    # Wall slump defect (near rims, r > 0.45)
    phi_wall = 0.15 * np.exp(- ((r - 0.5)**2) / (2 * 0.03**2)) * np.where(z > 0.18, 1.0, 0.0)
    # Dark-halo volcanic defect (eastern floor, r ~ 0.3-0.4, z ~ 0.1-0.2)
    phi_volcanic = 0.1 * np.exp(- ((r - 0.35)**2) / (2 * 0.04**2)) * np.exp(- ((z - 0.15)**2) / (2 * 0.03**2))
    return np.minimum(phi_central + phi_rille + phi_wall + phi_volcanic, 1.0)

print_with_timestamp("Interpolating initial phase-field...")
phi.interpolate(initial_phase_field)
phi_n.x.array[:] = phi.x.array
phi_max.x.array[:] = phi.x.array
fracture_history.x.array[:] = np.where(phi.x.array >= 0.1, 1.0, 0.0)
print_with_timestamp("Initial phase-field set.")

# Boundary conditions (fix bottom, free top with wall slumping)
def bottom_surface(x):
    return np.isclose(x[2], 0.0, atol=1e-5)
def lateral_sides(x):
    return np.logical_or(np.isclose(x[0], -L_x/2, atol=1e-5), np.isclose(x[0], L_x/2, atol=1e-5))

print_with_timestamp("Locating boundary condition dofs...")
V_u_x, _ = V_u.sub(0).collapse()
dofs_bottom = fem.locate_dofs_geometrical(V_u, bottom_surface)
dofs_lateral_x = fem.locate_dofs_geometrical(V_u_x, lateral_sides)
bc_bottom = [dirichletbc(np.array(0.0, dtype=ScalarType), dofs_bottom, V_u.sub(i)) for i in range(3)]
bc_lateral_x = dirichletbc(np.array(0.0, dtype=ScalarType), dofs_lateral_x, V_u.sub(0))
bcs = bc_bottom + [bc_lateral_x]
print_with_timestamp("Boundary conditions applied.")

# Dynamic pressure pulse for magmatic intrusion
print_with_timestamp("Defining dynamic pressure...")
max_pressure = 20e6 / E_ref  # 20 MPa peak for magmatic uplift
pressure_radius = 20e3 / L_ref  # 20 km
def pressure_function(t, x):
    r = np.sqrt(x[0]**2 + x[1]**2)
    uplift = max_pressure * np.exp(- (r**2) / (2 * pressure_radius**2)) * (1 - np.exp(- t / 0.05))
    return uplift

pressure = fem.Function(V_phi)
pressure.interpolate(lambda x: pressure_function(0.0, x))
pressure.name = "Pressure"

# Tag bottom facets for pressure application (z=0.0)
bottom_facets = mesh.locate_entities_boundary(refined_domain, refined_domain.topology.dim - 1,
                                              lambda x: np.isclose(x[2], 0.0, atol=1e-5))
facet_tags = np.ones(len(bottom_facets), dtype=np.int32)
facet_tag = mesh.meshtags(refined_domain, refined_domain.topology.dim - 1, bottom_facets, facet_tags)
print_with_timestamp("Pressure facets tagged.")

# Dynamic variational formulation
print_with_timestamp("Setting up dynamic variational forms...")
dx = ufl.Measure("dx", domain=refined_domain)
ds = ufl.Measure("ds", domain=refined_domain, subdomain_data=facet_tag)

v = ufl.TestFunction(V_u)
u_t = (u - 2 * u_n + u_nm1) / (dt * dt)
eps = ufl.sym(ufl.grad(u))
eps_n = ufl.sym(ufl.grad(u_n))
g = (1 - phi)**2 + epsilon

psi = lambda_/2 * ufl.tr(eps)**2 + mu * ufl.inner(eps, eps)
energy_elastic = g * psi * dx
inertia = rho * ufl.inner(u_t, v) * dx
energy_phi = Gc * (phi**2 / (2 * l0) + l0/2 * ufl.inner(ufl.grad(phi), ufl.grad(phi))) * dx

F_u = inertia + ufl.derivative(energy_elastic, u, v)
F_phi = ufl.derivative(energy_phi, phi, ufl.TestFunction(V_phi))

stress_tensor = g * (lambda_ * ufl.tr(eps) * ufl.Identity(3) + 2 * mu * eps)
stress_expr = fem.Expression(stress_tensor, V_sigma.element.interpolation_points())

traction = -pressure * ufl.FacetNormal(refined_domain)
external_work = ufl.inner(traction, v) * ds(1)
F_u -= external_work

print_with_timestamp("Variational forms set up.")

# Time stepping
num_steps = 200
dt = 0.0025
pressure_ramp_steps = 50

# Solver setup
print_with_timestamp("Setting up solvers...")
problem_u = NonlinearProblem(F_u, u, bcs=bcs)
solver_u = NewtonSolver(refined_domain.comm, problem_u)
solver_u.rtol = 1e-5
solver_u.atol = 1e-5
solver_u.max_it = 100
solver_u.convergence_criterion = "incremental"
solver_u.report = True
ksp_u = solver_u.krylov_solver
ksp_u.setType("gmres")
ksp_u.getPC().setType("hypre")
ksp_u.setTolerances(rtol=1e-6, atol=1e-6, max_it=1000)
ksp_u.setMonitor(lambda ksp, i, r: print_with_timestamp(f"Displacement KSP iteration {i}, residual norm {r}"))

problem_phi = NonlinearProblem(F_phi, phi)
solver_phi = NewtonSolver(refined_domain.comm, problem_phi)
solver_phi.rtol = 1e-6
solver_phi.atol = 1e-6
solver_phi.max_it = 20
solver_phi.convergence_criterion = "incremental"
solver_phi.report = True
ksp_phi = solver_phi.krylov_solver
ksp_phi.setType("gmres")
ksp_phi.getPC().setType("hypre")
ksp_phi.setTolerances(rtol=1e-8, atol=1e-8, max_it=1000)
ksp_phi.setMonitor(lambda ksp, i, r: print_with_timestamp(f"Phase-field KSP iteration {i}, residual norm {r}"))
print_with_timestamp("Solvers set up.")

# Create output directory
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
output_dir = f"/home/hamed/lunar_fracture/output_humboldt_new_{timestamp}"
if rank == 0:
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print_with_timestamp(f"Created output directory: {output_dir}")
print_with_timestamp("Output directory setup completed.")

# Output file
print_with_timestamp("Creating output file...")
xdmf_path = os.path.join(output_dir, "lunar_crater_progress.xdmf")
try:
    xdmf = io.XDMFFile(refined_domain.comm, xdmf_path, "w", encoding=io.XDMFFile.Encoding.HDF5)
    xdmf.write_mesh(refined_domain)
    xdmf.write_function(Gc, 0.0)
    xdmf.write_function(E, 0.0)
    xdmf.close()
except Exception as e:
    print_with_timestamp(f"error creating xdmf file {xdmf_path}: {str(e)}")
    sys.exit(1)

print_with_timestamp("Output file created.")
xdmf = io.XDMFFile(refined_domain.comm, xdmf_path, "a", encoding=io.XDMFFile.Encoding.HDF5)
print_with_timestamp("Output file reopened.")

# Simulation loop
print_with_timestamp("Starting simulation loop...")
for n in range(num_steps):
    print_with_timestamp(f"Beginning step {n+1}/{num_steps}...")
    t = (n + 1) * dt
    
    pressure.interpolate(lambda x: pressure_function(t, x))
    
    print_with_timestamp(f"Solving displacement at step {n+1}...")
    u_nm1.x.array[:] = u_n.x.array
    u_n.x.array[:] = u.x.array
    num_its, converged = solver_u.solve(u)
    print_with_timestamp(f"Displacement solver: iterations={num_its}, converged={converged}")
    u_norm = np.sqrt(np.sum(u.x.array**2))
    print_with_timestamp(f"Displacement norm at step {n+1}: {u_norm:.3e}")
    print_with_timestamp(f"Displacement solved at step {n+1}.")
    
    print_with_timestamp(f"Solving phase-field at step {n+1}...")
    phi_n.x.array[:] = phi.x.array
    num_its_phi, converged_phi = solver_phi.solve(phi)
    print_with_timestamp(f"Phase-field solver: iterations={num_its_phi}, converged={converged_phi}")
    phi_new = np.where(fracture_history.x.array == 1.0, phi.x.array, np.minimum(phi_n.x.array + 0.05 * (phi.x.array - phi_n.x.array), 1.0))
    phi.x.array[:] = phi_new
    phi.x.array[:] = np.minimum(phi.x.array, 1.0)
    phi_max.x.array[:] = np.maximum(phi_max.x.array, phi.x.array)
    fracture_history.x.array[:] = np.where(phi_max.x.array >= 0.1, 1.0, fracture_history.x.array)
    print_with_timestamp(f"Phase-field solved at step {n+1}.")
    
    sigma.interpolate(stress_expr)
    
    phi_array = phi.x.array
    min_phi = phi_array.min()
    max_phi = phi_array.max()
    mean_phi = phi_array.sum() / len(phi_array)
    
    if (n + 1) % 10 == 0 or (n + 1) == num_steps:
        print_with_timestamp(f"Writing output for step {n+1}...")
        xdmf.write_function(u, t)
        xdmf.write_function(phi, t)
        xdmf.write_function(phi_max, t)
        xdmf.write_function(sigma, t)
        xdmf.write_function(fracture_history, t)
        print_with_timestamp(f"Output written for step {n+1}.")
    
    print_with_timestamp(f"Step {n+1}/{num_steps}, t={t:.3f}, "
                        f"phi_min={min_phi:.3e}, phi_max={max_phi:.3e}, phi_mean={mean_phi:.3e}")

print_with_timestamp("Simulation completed.")
xdmf.close()
