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

# Function to print with timestamp
def print_with_timestamp(message):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)

# Start of simulation
print_with_timestamp("Starting simulation...")

# Reference scales
L_ref = 50e3  # 50 km
E_ref = 50e9  # 50 GPa

# Domain dimensions (non-dimensional)
L_x, L_y, L_z = 1.0, 1.0, 0.2  # 50 km x 50 km x 10 km
nx, ny, nz = 80, 80, 16

# Create mesh
print_with_timestamp("Creating mesh...")
domain = mesh.create_box(MPI.COMM_WORLD, 
                         [np.array([-L_x/2, -L_y/2, 0.0]), np.array([L_x/2, L_y/2, L_z])],
                         [nx, ny, nz], cell_type=mesh.CellType.tetrahedron)
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Mesh created.")

# Function spaces
print_with_timestamp("Creating function spaces...")
V_u = fem.functionspace(domain, ("P", 1, (domain.geometry.dim,)))  # Displacement
V_phi = fem.functionspace(domain, ("P", 1))  # Phase-field
V_sigma = fem.functionspace(domain, ("P", 1, (3, 3)))  # Stress tensor (symmetric 3x3)
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Function spaces created.")

# Define functions
print_with_timestamp("Defining functions...")
u = Function(V_u, name="Displacement")
phi = Function(V_phi, name="PhaseField")
phi_max = Function(V_phi, name="CumulativePhaseField")  # Cumulative maximum phase-field
sigma = Function(V_sigma, name="Stress")  # Stress tensor
u_n = Function(V_u)
phi_n = Function(V_phi)
print_with_timestamp("Functions defined.")

# Material parameters (non-dimensional)
E = 1.0  # E / E_ref = 50 GPa / 50 GPa
nu = 0.25  # Poisson's ratio for lunar crust
mu = E / (2 * (1 + nu))  # Shear modulus
lambda_ = E * nu / ((1 + nu) * (1 - 2 * nu))  # Lame's first parameter
l0 = 1250 / L_ref  # Length scale: 1250 m
Gc = 37500 / (E_ref * L_ref)  # Fracture toughness: 37,500 J/m^2 (adjusted to slow fracture growth)

print_with_timestamp(f"Material parameters: E={E:.3f}, nu={nu:.3f}, mu={mu:.3f}, lambda={lambda_:.3f}, Gc={Gc:.3e}, l0={l0:.3e}")

# Initial phase-field with defects
def initial_phase_field(x):
    r = np.sqrt(x[0]**2 + x[1]**2)
    phi_central = 0.5 * np.exp(- (r**2) / (2 * 0.02**2)) * np.exp(- ((x[2] - 0.18)**2) / (2 * 0.01**2))
    phi_secondary = 0.3 * np.exp(- ((r - 0.1)**2) / (2 * 0.03**2)) * np.exp(- ((x[2] - 0.18)**2) / (2 * 0.01**2))
    points = [(0.1, 0.1, 0.15), (-0.2, 0.2, 0.18), (0.15, -0.15, 0.16)]
    sigma = 0.01
    phi_random = 0.0
    for p in points:
        dist = np.sqrt((x[0] - p[0])**2 + (x[1] - p[1])**2 + (x[2] - p[2])**2)
        phi_random += 0.3 * np.exp(- (dist**2) / (2 * sigma**2))
    return np.minimum(phi_central + phi_secondary + phi_random, 1.0)

print_with_timestamp("Interpolating initial phase-field...")
phi.interpolate(initial_phase_field)
phi_n.x.array[:] = phi.x.array
phi_max.x.array[:] = phi.x.array  # Initialize phi_max with initial phi
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Initial phase-field set.")

# Boundary conditions (fix bottom edges in z-direction only)
def bottom_edges_z(x):
    return np.logical_and(
        np.isclose(x[2], 0.0, atol=1e-5),
        np.logical_or(
            np.logical_or(np.isclose(x[0], -L_x/2, atol=1e-2), np.isclose(x[0], L_x/2, atol=1e-2)),
            np.logical_or(np.isclose(x[1], -L_y/2, atol=1e-2), np.isclose(x[1], L_y/2, atol=1e-2))
        )
    )

print_with_timestamp("Locating boundary condition dofs...")
dofs_bottom = fem.locate_dofs_geometrical(V_u, bottom_edges_z)
V_u_z, _ = V_u.sub(2).collapse()
dofs_bottom_z = fem.locate_dofs_geometrical(V_u_z, bottom_edges_z)
bc_u = dirichletbc(np.array(0.0, dtype=np.float64), dofs_bottom_z, V_u.sub(2))
print_with_timestamp("Boundary conditions applied.")

# Pressure points
pressure_radius = 4e3 / L_ref  # 4 km
num_points = 5
angles = np.linspace(0, 2*np.pi, num_points, endpoint=False)
pressure_points = [(pressure_radius * np.cos(theta), pressure_radius * np.sin(theta), 0.0) for theta in angles]
max_pressure = 5e6 / E_ref  # 5 MPa (adjusted to slow fracture growth)

print_with_timestamp("Tagging pressure facets...")
bottom_facets = mesh.locate_entities_boundary(domain, domain.topology.dim - 1, 
                                              lambda x: np.isclose(x[2], 0.0, atol=1e-5))
domain.topology.create_connectivity(domain.topology.dim - 1, 0)
facet_to_vertex = domain.topology.connectivity(domain.topology.dim - 1, 0)
vertices = domain.geometry.x
centroids = np.zeros((len(bottom_facets), 3), dtype=np.float64)
for i, facet in enumerate(bottom_facets):
    vertex_indices = facet_to_vertex.links(facet)
    centroid = np.mean(vertices[vertex_indices], axis=0)
    centroids[i] = centroid

def point_load_marker(x):
    tol = 1e3 / L_ref  # 1 km
    tags = np.zeros(x.shape[0], dtype=np.int32)
    for i, point in enumerate(pressure_points):
        distances = np.sqrt((x[:, 0] - point[0])**2 + (x[:, 1] - point[1])**2 + (x[:, 2] - point[2])**2)
        tags[distances < tol] = i + 1
    return tags

facet_tags = point_load_marker(centroids)
facet_tag = mesh.meshtags(domain, domain.topology.dim - 1, bottom_facets, facet_tags)
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Pressure facets tagged.")

# Variational formulation
print_with_timestamp("Setting up variational forms...")
dx = ufl.Measure("dx", domain=domain)
ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tag)

eps = ufl.sym(ufl.grad(u))
eps_n = ufl.sym(ufl.grad(u_n))
g = (1 - phi)**2 + 1e-1  # Residual stiffness (back to 1e-1, optional adjustment)
psi = lambda_/2 * ufl.tr(eps)**2 + mu * ufl.inner(eps, eps)
psi_n = lambda_/2 * ufl.tr(eps_n)**2 + mu * ufl.inner(eps_n, eps_n)
energy_elastic = g * psi * dx

energy_phi = Gc * (phi**2 / (2 * l0) + l0/2 * ufl.inner(ufl.grad(phi), ufl.grad(phi))) * dx

energy = energy_elastic + energy_phi

F_u = ufl.derivative(energy, u, ufl.TestFunction(V_u))
F_phi = ufl.derivative(energy, phi, ufl.TestFunction(V_phi))

# Compute stress
I = ufl.Identity(3)
stress_tensor = g * (lambda_ * ufl.tr(eps) * I + 2 * mu * eps)
stress_expr = fem.Expression(stress_tensor, V_sigma.element.interpolation_points())

print_with_timestamp("Variational forms set up.")

# Time stepping
num_steps = 100
dt = 0.005
pressure_ramp_steps = 10
initial_pressure_factor = 0.01
pressure = fem.Constant(domain, 0.0)

# External work from pressure (apply upward)
traction = -pressure * ufl.FacetNormal(domain)
external_work_terms = [ufl.inner(traction, ufl.TestFunction(V_u)) * ds(i + 1) for i in range(num_points)]
external_work = sum(external_work_terms)
F_u -= external_work

# Solver setup
print_with_timestamp("Setting up solvers...")
problem_u = NonlinearProblem(F_u, u, bcs=[bc_u])
solver_u = NewtonSolver(domain.comm, problem_u)
solver_u.rtol = 1e-4
solver_u.atol = 1e-4
solver_u.max_it = 50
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
solver_phi.max_it = 50
solver_phi.convergence_criterion = "incremental"
solver_phi.report = True
ksp_phi = solver_phi.krylov_solver
ksp_phi.setType("gmres")
ksp_phi.getPC().setType("hypre")
ksp_phi.setTolerances(rtol=1e-6, atol=1e-6, max_it=1000)
ksp_phi.setMonitor(lambda ksp, i, r: print_with_timestamp(f"Phase-field KSP iteration {i}, residual norm {r}"))
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Solvers set up.")

# Create output directory
output_dir = "output"
if MPI.COMM_WORLD.rank == 0:
    os.makedirs(output_dir, exist_ok=True)
    print_with_timestamp(f"Created or verified output directory: {output_dir}")
MPI.COMM_WORLD.Barrier()

# Output file
print_with_timestamp("Creating output file...")
xdmf_path = os.path.join(output_dir, "lunar_crater_progress.xdmf")
xdmf = io.XDMFFile(domain.comm, xdmf_path, "w")
xdmf.write_mesh(domain)
MPI.COMM_WORLD.Barrier()
print_with_timestamp("Output file created.")

# Simulation loop
print_with_timestamp("Starting simulation loop...")
for n in range(num_steps):
    print_with_timestamp(f"Beginning step {n+1}/{num_steps}...")
    t = (n + 1) * dt
    if n < pressure_ramp_steps:
        pressure_factor = initial_pressure_factor + (1.0 - initial_pressure_factor) * (n / pressure_ramp_steps)
    else:
        pressure_factor = 1.0
    pressure_value = max_pressure * pressure_factor
    pressure.value = pressure_value
    
    print_with_timestamp(f"Solving displacement at step {n+1}...")
    u_n.x.array[:] = u.x.array
    solver_u.solve(u)
    u_norm = np.sqrt(MPI.COMM_WORLD.allreduce(np.sum(u.x.array**2), op=MPI.SUM))
    print_with_timestamp(f"Displacement norm at step {n+1}: {u_norm:.3e}")
    print_with_timestamp(f"Displacement solved at step {n+1}.")
    
    print_with_timestamp(f"Solving phase-field at step {n+1}...")
    phi_n.x.array[:] = phi.x.array
    solver_phi.solve(phi)
    phi.x.array[:] = np.maximum(phi.x.array, phi_n.x.array)
    phi.x.array[:] = np.minimum(phi.x.array, 1.0)
    # Update cumulative phase-field
    phi_max.x.array[:] = np.maximum(phi_max.x.array, phi.x.array)
    print_with_timestamp(f"Phase-field solved at step {n+1}.")
    
    # Compute and store stress
    sigma.interpolate(stress_expr)
    
    # Compute phase-field statistics
    phi_array = phi.x.array
    min_phi = MPI.COMM_WORLD.allreduce(phi_array.min(), op=MPI.MIN)
    max_phi = MPI.COMM_WORLD.allreduce(phi_array.max(), op=MPI.MAX)
    mean_phi = MPI.COMM_WORLD.allreduce(phi_array.sum(), op=MPI.SUM) / MPI.COMM_WORLD.allreduce(len(phi_array), op=MPI.SUM)
    
    # Write output
    print_with_timestamp(f"Writing output for step {n+1}...")
    xdmf.write_function(u, t)
    xdmf.write_function(phi, t)
    xdmf.write_function(phi_max, t)  # Save cumulative phase-field
    xdmf.write_function(sigma, t)
    MPI.COMM_WORLD.Barrier()
    print_with_timestamp(f"Output written for step {n+1}.")
    
    print_with_timestamp(f"Step {n+1}/{num_steps}, t={t:.3f}, Pressure={pressure_value*E_ref/1e6:.2f} MPa, "
                        f"phi_min={min_phi:.3e}, phi_max={max_phi:.3e}, phi_mean={mean_phi:.3e}")

print_with_timestamp("Simulation completed.")
xdmf.close()
