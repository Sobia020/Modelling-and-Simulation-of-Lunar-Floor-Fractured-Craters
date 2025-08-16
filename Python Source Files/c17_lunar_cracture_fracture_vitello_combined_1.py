import numpy as np
from mpi4py import MPI
import dolfinx
from dolfinx import fem, mesh, io
from dolfinx.fem import Function, FunctionSpace, dirichletbc
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
import ufl
from datetime import datetime
import sys
import os
import shutil

# MPI setup
comm = MPI.COMM_WORLD
rank = comm.Get_rank()

# Function to print with timestamp (only rank 0)
def print_with_timestamp(message):
    if rank == 0:
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {message}", flush=True)

# Start of simulation
print_with_timestamp("Starting simulation...")

# Reference scales
L_ref = 50e3  # 50 km
E_ref = 50e9  # 50 GPa

# Domain dimensions (non-dimensional)
L_x, L_y, L_z = 1.0, 1.0, 0.2  # 50 km x 50 km x 10 km
nx, ny, nz = 100, 100, 20  # Refined mesh

# Create a flat box mesh
print_with_timestamp("Creating flat box mesh...")
domain = mesh.create_box(MPI.COMM_WORLD, 
                         [np.array([-L_x/2, -L_y/2, 0.0]), np.array([L_x/2, L_y/2, L_z])],
                         [nx, ny, nz], cell_type=mesh.CellType.tetrahedron)
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Flat box mesh created.")

# Function spaces
print_with_timestamp("Creating function spaces...")
V_u = fem.functionspace(domain, ("P", 1, (domain.geometry.dim,)))  # Displacement
V_phi = fem.functionspace(domain, ("P", 1))  # Phase-field
V_sigma = fem.functionspace(domain, ("P", 1, (3, 3)))  # Stress tensor
V_scalar = fem.functionspace(domain, ("P", 1))  # For spatially varying Gc, E, lambda, mu
print_with_timestamp("Function spaces created.")

# Define functions
print_with_timestamp("Defining functions...")
u = Function(V_u, name="Displacement")
phi = Function(V_phi, name="PhaseField")
phi_max = Function(V_phi, name="CumulativePhaseField")
fracture_history = Function(V_phi, name="FractureHistory")
sigma = Function(V_sigma, name="Stress")
u_n = Function(V_u)
phi_n = Function(V_phi)
Gc = Function(V_scalar, name="FractureToughness")
E = Function(V_scalar, name="YoungsModulus")
lambda_ = Function(V_scalar, name="LameLambda")
mu = Function(V_scalar, name="LameMu")
print_with_timestamp("Functions defined.")

# Set initial displacement
def initial_displacement(x):
    return np.stack([np.zeros_like(x[0]), np.zeros_like(x[1]), np.zeros_like(x[2])])
u.interpolate(initial_displacement)
u_n.x.array[:] = u.x.array

# Material parameters (non-dimensional)
nu = 0.25
l0 = 1000 / L_ref  # 1000 m
epsilon = 1e-3

# Spatially varying material properties (layered lunar crust)
def youngs_modulus(x):
    E_bulk = 1.0  # 50 GPa (basalt)
    E_surface = 0.1  # 5 GPa (regolith, top 500 m or z > 0.19)
    return np.where(x[2] > 0.18, E_surface, E_bulk)

def fracture_toughness(x):
    Gc_base = 200000 / (E_ref * L_ref)  # 200,000 J/m^2 (basalt)
    Gc_min = 180000 / (E_ref * L_ref)
    Gc_max = 220000 / (E_ref * L_ref)
    Gc_surface = 9000 / (E_ref * L_ref)  # 9000 J/m^2 (regolith)
    r = np.sqrt(x[0]**2 + x[1]**2)
    center_reduction = np.exp(- (r**2) / (2 * 0.05**2))
    Gc_bulk = Gc_base * (1.0 - 0.2 * center_reduction)
    Gc_bulk = np.clip(Gc_bulk, Gc_min, Gc_max)
    return np.where(x[2] > 0.18, Gc_surface, Gc_bulk)

# Define functions for Lame parameters based on Young's modulus
def lame_lambda(x):
    E_vals = youngs_modulus(x)
    return E_vals * nu / ((1 + nu) * (1 - 2 * nu))

def lame_mu(x):
    E_vals = youngs_modulus(x)
    return E_vals / (2 * (1 + nu))

print_with_timestamp("Interpolating material properties...")
E.interpolate(youngs_modulus)
Gc.interpolate(fracture_toughness)
lambda_.interpolate(lame_lambda)
mu.interpolate(lame_mu)
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Material properties set.")

print_with_timestamp(f"Material parameters: nu={nu:.3f}, l0={l0:.3e}, epsilon={epsilon:.3e}")

# Initial phase-field with defects (two large concentric, natural radial)
def initial_phase_field(x):
    r = np.sqrt(x[0]**2 + x[1]**2)
    # Central perturbation (weaker to allow concentric growth)
    phi_central = 0.01 * np.exp(- (r**2) / (2 * 0.02**2)) * np.exp(- ((x[2] - 0.18)**2) / (2 * 0.01**2))
    # Two larger concentric defects
    phi_concentric = 0.0
    radii = [0.05, 0.1]  # 2.5 km and 5 km
    amplitudes = [0.3, 0.25]  # Stronger amplitudes for prominent defects
    for radius, amp in zip(radii, amplitudes):
        dist = np.abs(r - radius)
        phi_concentric += amp * np.exp(- (dist**2) / (2 * 0.01**2)) * np.exp(- ((x[2] - 0.18)**2) / (2 * 0.01**2))
    # Naturally forming radial defects (perturbed angles for natural look)
    phi_radial = 0.0
    num_radial = 6  # Fewer for natural spacing
    angles = np.linspace(0, 2*np.pi, num_radial, endpoint=False) + np.random.uniform(-0.1, 0.1, num_radial)
    for theta in angles:
        dist = np.abs(x[1] * np.cos(theta) - x[0] * np.sin(theta))
        radial_width = 0.015  # Wider for natural spread
        z_width = 0.015  # Slightly deeper
        phi_radial += 0.2 * np.exp(- (dist**2) / (2 * radial_width**2)) * np.exp(- ((x[2] - 0.18)**2) / (2 * z_width**2))
    # Random perturbations (reduced to avoid overwhelming)
    phi_random = 0.0
    num_random = 20
    np.random.seed(42)
    random_centers = np.random.uniform(low=[-0.5, -0.5, 0.17], high=[0.5, 0.5, 0.20], size=(num_random, 3))
    for center in random_centers:
        dist = np.sqrt((x[0] - center[0])**2 + (x[1] - center[1])**2 + (x[2] - center[2])**2)
        phi_random += 0.1 * np.exp(- (dist**2) / (2 * 0.01**2))
    return np.minimum(phi_central + phi_concentric + phi_radial + phi_random, 1.0)

print_with_timestamp("Interpolating initial phase-field...")
phi.interpolate(initial_phase_field)
phi_n.x.array[:] = phi.x.array
phi_max.x.array[:] = phi.x.array
fracture_history.x.array[:] = np.where(phi.x.array >= 0.1, 1.0, 0.0)  # Lock initial fractures
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Initial phase-field set.")

# Compute and print initial phi statistics
phi_array = phi.x.array
min_phi = MPI.COMM_WORLD.allreduce(phi_array.min(), op=MPI.MIN)
max_phi = MPI.COMM_WORLD.allreduce(phi_array.max(), op=MPI.MAX)
mean_phi = MPI.COMM_WORLD.allreduce(phi_array.sum(), op=MPI.SUM) / MPI.COMM_WORLD.allreduce(len(phi_array), op=MPI.SUM)
print_with_timestamp(f"Initial phi statistics: phi_min={min_phi:.3e}, phi_max={max_phi:.3e}, phi_mean={mean_phi:.3e}")

# Boundary conditions (allow uplift, prevent rigid-body motion)
def lateral_sides(x):
    return np.logical_or(np.isclose(x[0], -L_x/2, atol=1e-5), np.isclose(x[0], L_x/2, atol=1e-5))

print_with_timestamp("Locating boundary condition dofs...")
V_u_x, _ = V_u.sub(0).collapse()
dofs_lateral_x = fem.locate_dofs_geometrical(V_u_x, lateral_sides)
bc_u_x = dirichletbc(np.array(0.0, dtype=np.float64), dofs_lateral_x, V_u.sub(0))
bcs = [bc_u_x]
print_with_timestamp("Boundary conditions applied.")

# Gaussian pressure centered at the origin (at z=0.0, upward)
print_with_timestamp("Defining Gaussian pressure...")
max_pressure = 10.5e6 / E_ref  # 10.5 MPa
pressure_radius = 2e3 / L_ref  # 2 km
def pressure_function(x):
    r = np.sqrt(x[0]**2 + x[1]**2)
    return max_pressure * np.exp(- (r**2) / (2 * pressure_radius**2))

pressure = fem.Function(V_phi)
pressure.interpolate(pressure_function)
pressure.name = "Pressure"

# Tag bottom facets for pressure application (z=0.0)
bottom_facets = mesh.locate_entities_boundary(domain, domain.topology.dim - 1, 
                                              lambda x: np.isclose(x[2], 0.0, atol=1e-5))
facet_tags = np.ones(len(bottom_facets), dtype=np.int32)
facet_tag = mesh.meshtags(domain, domain.topology.dim - 1, bottom_facets, facet_tags)
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Pressure facets tagged.")

# Define pressure factor before variational forms
pressure_factor = fem.Constant(domain, 0.0)

# Variational formulation
print_with_timestamp("Setting up variational forms...")
dx = ufl.Measure("dx", domain=domain)
ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tag)

eps = ufl.sym(ufl.grad(u))
eps_n = ufl.sym(ufl.grad(u_n))
g = (1 - phi)**2 + epsilon

# Elastic energy with spatially varying properties
psi = lambda_/2 * ufl.tr(eps)**2 + mu * ufl.inner(eps, eps)
psi_n = lambda_/2 * ufl.tr(eps_n)**2 + mu * ufl.inner(eps_n, eps_n)
energy_elastic = g * psi * dx

# Lithostatic stress with lunar gravity (applied only in z-direction)
rho_g = (2700 * 1.625) / (E_ref)  # Lunar gravity: 1.625 m/s^2
sigma_lith = -rho_g * (L_z - ufl.SpatialCoordinate(domain)[2])
sigma_lith_tensor = ufl.as_tensor([
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, sigma_lith]
])
energy_lith = -ufl.inner(sigma_lith_tensor, eps) * dx
energy_elastic += energy_lith

energy_phi = Gc * (phi**2 / (2 * l0) + l0/2 * ufl.inner(ufl.grad(phi), ufl.grad(phi))) * dx

energy = energy_elastic + energy_phi

F_u = ufl.derivative(energy, u, ufl.TestFunction(V_u))
F_phi = ufl.derivative(energy, phi, ufl.TestFunction(V_phi))

# Compute stress
stress_tensor = g * (lambda_ * ufl.tr(eps) * ufl.Identity(3) + 2 * mu * eps) + sigma_lith_tensor
stress_expr = fem.Expression(stress_tensor, V_sigma.element.interpolation_points())

# Apply pressure as traction (upward load at z=0.0)
traction = -pressure * pressure_factor * ufl.FacetNormal(domain)
external_work = ufl.inner(traction, ufl.TestFunction(V_u)) * ds(1)
F_u -= external_work

print_with_timestamp("Variational forms set up.")

# Time stepping
num_steps = 100
dt = 0.005
pressure_ramp_steps = 100  # Ramp over all steps
initial_pressure_factor = 0.1

# Solver setup
print_with_timestamp("Setting up solvers...")
problem_u = NonlinearProblem(F_u, u, bcs=bcs)
solver_u = NewtonSolver(domain.comm, problem_u)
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
solver_phi = NewtonSolver(domain.comm, problem_phi)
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
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Solvers set up.")

# Create output directory with timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # Includes milliseconds
output_dir = f"/home/hamed/lunar_fracture/output_vitello_1_{timestamp}"
if rank == 0:
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)  # Remove existing directory
    os.makedirs(output_dir, exist_ok=True)
    print_with_timestamp(f"Created or verified output directory: {output_dir}")
MPI.COMM_WORLD.Barrier()

# Output files with error handling
print_with_timestamp("Creating output files...")
xdmf_path = os.path.join(output_dir, "lunar_crater_progress_vitello_1.xdmf")
xdmf_surface_path = os.path.join(output_dir, "surface_fractures_vitello_1.xdmf")

try:
    print_with_timestamp(f"Rank {rank} attempting to create xdmf file: {xdmf_path}")
    xdmf = io.XDMFFile(domain.comm, xdmf_path, "w", encoding=io.XDMFFile.Encoding.HDF5)
    print_with_timestamp(f"Rank {rank} writing mesh to xdmf file: {xdmf_path}")
    xdmf.write_mesh(domain)
    print_with_timestamp(f"Rank {rank} writing Gc to xdmf file: {xdmf_path}")
    xdmf.write_function(Gc, 0.0)
    print_with_timestamp(f"Rank {rank} writing E to xdmf file: {xdmf_path}")
    xdmf.write_function(E, 0.0)
    print_with_timestamp(f"Rank {rank} closing xdmf file: {xdmf_path}")
    xdmf.close()
except Exception as e:
    print_with_timestamp(f"Rank {rank} error creating xdmf file {xdmf_path}: {str(e)}")
    sys.exit(1)

try:
    print_with_timestamp(f"Rank {rank} attempting to create xdmf_surface file: {xdmf_surface_path}")
    xdmf_surface = io.XDMFFile(domain.comm, xdmf_surface_path, "w", encoding=io.XDMFFile.Encoding.HDF5)
    print_with_timestamp(f"Rank {rank} writing mesh to xdmf_surface file: {xdmf_surface_path}")
    xdmf_surface.write_mesh(domain)
    print_with_timestamp(f"Rank {rank} closing xdmf_surface file: {xdmf_surface_path}")
    xdmf_surface.close()
except Exception as e:
    print_with_timestamp(f"Rank {rank} error creating xdmf_surface file {xdmf_surface_path}: {str(e)}")
    sys.exit(1)

MPI.COMM_WORLD.Barrier()
print_with_timestamp("Output files created.")

# Reopen files for all processes
xdmf = io.XDMFFile(domain.comm, xdmf_path, "a", encoding=io.XDMFFile.Encoding.HDF5)
xdmf_surface = io.XDMFFile(domain.comm, xdmf_surface_path, "a", encoding=io.XDMFFile.Encoding.HDF5)

# Function to project phase-field onto the surface
def project_surface_phase_field(phi_func, t, z_min=0.18):
    V_surface = fem.functionspace(domain, ("P", 1))
    surface_phi = Function(V_surface, name=f"SurfacePhaseField_t_{t:.3f}")
    phi_array = phi_func.x.array
    coords = phi_func.function_space.tabulate_dof_coordinates()
    z_coords = coords[:, 2]
    surface_points = (z_coords >= z_min)
    surface_phi.x.array[:] = 0.0
    surface_phi.x.array[surface_points] = phi_array[surface_points]
    return surface_phi

def project_surface_displacement(u_func, t, z_min=0.18):
    V_surface_vec = fem.functionspace(domain, ("P", 1, (domain.geometry.dim,)))
    surface_u = Function(V_surface_vec, name=f"SurfaceDisplacement_t_{t:.3f}")
    u_expr = fem.Expression(u_func, V_surface_vec.element.interpolation_points())
    surface_u.interpolate(u_expr)
    coords = V_surface_vec.tabulate_dof_coordinates()
    z_coords = coords[:, 2]
    surface_points = (z_coords >= z_min)
    dofs = V_surface_vec.dofmap.dof_layout.num_dofs * domain.geometry.dim
    surface_u_array = surface_u.x.array
    for i in range(domain.geometry.dim):
        surface_u_array[i::domain.geometry.dim] *= surface_points
    surface_u.x.array[:] = surface_u_array
    return surface_u

MPI.COMM_WORLD.Barrier()
print_with_timestamp("Output files created.")

# Simulation loop
print_with_timestamp("Starting simulation loop...")
for n in range(num_steps):
    print_with_timestamp(f"Beginning step {n+1}/{num_steps}...")
    t = (n + 1) * dt
    if n < pressure_ramp_steps:
        pf = initial_pressure_factor + (1.0 - initial_pressure_factor) * (n / pressure_ramp_steps)
    else:
        pf = 1.0
    pressure_factor.value = pf
    
    print_with_timestamp(f"Solving displacement at step {n+1}...")
    u_n.x.array[:] = u.x.array
    num_its, converged = solver_u.solve(u)
    print_with_timestamp(f"Displacement solver: iterations={num_its}, converged={converged}")
    u_norm = np.sqrt(MPI.COMM_WORLD.allreduce(np.sum(u.x.array**2), op=MPI.SUM))
    print_with_timestamp(f"Displacement norm at step {n+1}: {u_norm:.3e}")
    print_with_timestamp(f"Displacement solved at step {n+1}.")
    
    print_with_timestamp(f"Solving phase-field at step {n+1}...")
    phi_n.x.array[:] = phi.x.array
    num_its_phi, converged_phi = solver_phi.solve(phi)
    print_with_timestamp(f"Phase-field solver: iterations={num_its_phi}, converged={converged_phi}")
    # Preserve initial fracture shape by limiting new growth
    phi_new = np.maximum(phi_n.x.array, phi.x.array)  # Allow growth only where new damage occurs
    phi.x.array[:] = np.where(fracture_history.x.array == 1.0, phi.x.array, phi_new)  # Lock initial fractures
    phi.x.array[:] = np.minimum(phi.x.array, 1.0)
    phi_max.x.array[:] = np.maximum(phi_max.x.array, phi.x.array)
    fracture_history.x.array[:] = np.where(phi_max.x.array >= 0.1, 1.0, fracture_history.x.array)  # Update history
    print_with_timestamp(f"Phase-field solved at step {n+1}.")
    
    sigma.interpolate(stress_expr)
    
    # Write surface data at every step
    surface_phi = project_surface_phase_field(phi, t, z_min=0.18)
    surface_phi_max = project_surface_phase_field(phi_max, t, z_min=0.18)
    surface_u = project_surface_displacement(u, t, z_min=0.18)
    surface_fracture_history = project_surface_phase_field(fracture_history, t, z_min=0.18)
    xdmf_surface.write_function(surface_phi, t)
    xdmf_surface.write_function(surface_phi_max, t)
    xdmf_surface.write_function(surface_u, t)
    xdmf_surface.write_function(surface_fracture_history, t)
    
    phi_array = phi.x.array
    min_phi = MPI.COMM_WORLD.allreduce(phi_array.min(), op=MPI.MIN)
    max_phi = MPI.COMM_WORLD.allreduce(phi_array.max(), op=MPI.MAX)
    mean_phi = MPI.COMM_WORLD.allreduce(phi_array.sum(), op=MPI.SUM) / MPI.COMM_WORLD.allreduce(len(phi_array), op=MPI.SUM)
    
    if (n + 1) % 10 == 0 or (n + 1) == num_steps:
        print_with_timestamp(f"Writing output for step {n+1}...")
        xdmf.write_function(u, t)
        xdmf.write_function(phi, t)
        xdmf.write_function(phi_max, t)
        xdmf.write_function(sigma, t)
        xdmf.write_function(fracture_history, t)
        MPI.COMM_WORLD.Barrier()
        print_with_timestamp(f"Output written for step {n+1}.")
    
    print_with_timestamp(f"Step {n+1}/{num_steps}, t={t:.3f}, Pressure factor={pf:.3f}, "
                        f"phi_min={min_phi:.3e}, phi_max={max_phi:.3e}, phi_mean={mean_phi:.3e}")

print_with_timestamp("Simulation completed.")
xdmf.close()
xdmf_surface.close()
