import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import fem, io, mesh
from dolfinx.fem import Function, dirichletbc
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
from petsc4py.PETSc import ScalarType, Options
import psutil
import os

# Version
print(f"Script version: lunar_crater_fracture_humboldt_updated_v0.9.2 (last updated 07:10 PM IST, June 11, 2025)", flush=True)

# Reference scales for non-dimensionalization
L_ref = 100e3  # Reference length: 100 km
E_ref = 50e9   # Reference stiffness: 50 GPa

# Domain dimensions (non-dimensional)
L_x, L_y, L_z = 1.0, 1.0, 0.1  # 100 km x 100 km x 10 km -> 1 x 1 x 0.1

# Mesh resolution (reduced to lower memory usage)
nx, ny, nz = 80, 80, 16

# Material properties (non-dimensional)
E = 1.0  # E / E_ref
nu = 0.25
Gc = 50 / (E_ref * L_ref)  # Gc / (E_ref * L_ref)
l0 = 100 / L_ref  # 100 m / 100 km = 0.001

# Lame parameters (non-dimensional)
mu = E / (2 * (1 + nu))
lambda_ = E * nu / ((1 + nu) * (1 - 2 * nu))

# Time stepping
num_steps = 50
dt = 0.01  # Reduced for stability (was 0.02)
max_pressure = 20e6 / E_ref  # Increased to 20 MPa / E_ref (was 10 MPa)
initial_pressure_factor = 0.01
pressure_ramp_steps = 5

# Create mesh (non-dimensional domain)
print("Creating mesh...", flush=True)
domain = mesh.create_box(MPI.COMM_WORLD, [np.array([-L_x/2, -L_y/2, 0.0]), np.array([L_x/2, L_y/2, L_z])],
                         [nx, ny, nz], cell_type=mesh.CellType.tetrahedron)
MPI.COMM_WORLD.Barrier()
print("Mesh created.", flush=True)
print(f"Memory usage before mesh creation: RSS={psutil.Process().memory_info().rss/1024**2:.2f} MB, VMS={psutil.Process().memory_info().vms/1024**2:.2f} MB", flush=True)

# Function spaces
print("Creating function spaces...", flush=True)
V_u = fem.functionspace(domain, ("P", 1, (domain.geometry.dim,)))  # Displacement (non-dimensional)
V_phi = fem.functionspace(domain, ("P", 1))  # Phase-field (scalar)
MPI.COMM_WORLD.Barrier()
print(f"Memory usage after function spaces: RSS={psutil.Process().memory_info().rss/1024**2:.2f} MB, VMS={psutil.Process().memory_info().vms/1024**2:.2f} MB", flush=True)

# Trial and test functions
u = Function(V_u)
u_t = ufl.TestFunction(V_u)
phi = Function(V_phi)
phi_t = ufl.TestFunction(V_phi)

# Initial phase-field (non-dimensional coordinates)
def initial_phase_field(x):
    r = np.sqrt(x[0]**2 + x[1]**2 + (x[2] - 0.05)**2)
    exponent = -r**2 / (2 * (l0/2)**2)
    exponent = np.maximum(exponent, -500)
    defect = 0.5 * np.exp(exponent)
    return np.minimum(defect, 1.0)

print("Interpolating initial phase-field...", flush=True)
phi.interpolate(initial_phase_field)
MPI.COMM_WORLD.Barrier()
print(f"Memory usage after phase-field initialization: RSS={psutil.Process().memory_info().rss/1024**2:.2f} MB, VMS={psutil.Process().memory_info().vms/1024**2:.2f} MB", flush=True)

# Compute global phase-field statistics
phi_array = phi.x.array
min_phi = MPI.COMM_WORLD.allreduce(phi_array.min(), op=MPI.MIN)
max_phi = MPI.COMM_WORLD.allreduce(phi_array.max(), op=MPI.MAX)
sum_phi = MPI.COMM_WORLD.allreduce(phi_array.sum(), op=MPI.SUM)
n_dofs = MPI.COMM_WORLD.allreduce(len(phi_array), op=MPI.SUM)
mean_phi = sum_phi / n_dofs
sum_phi2 = MPI.COMM_WORLD.allreduce(np.sum(phi_array**2), op=MPI.SUM)
mean_phi2 = sum_phi2 / n_dofs
std_phi = np.sqrt(max(mean_phi2 - mean_phi**2, 0.0))
print(f"Initial phase-field: Min={min_phi:.2e}, Max={max_phi:.2e}, Mean={mean_phi:.2e}, Std={std_phi:.2e}", flush=True)

# Boundary conditions (minimal to prevent rigid body motion)
def corner_point(x):
    return np.logical_and(np.logical_and(np.isclose(x[0], -L_x/2, atol=1e-5), np.isclose(x[1], -L_y/2, atol=1e-5)),
                          np.isclose(x[2], 0.0, atol=1e-5))

corner_dofs = fem.locate_dofs_geometrical(V_u, corner_point)
bc_corner = dirichletbc(np.array([0.0, 0.0, 0.0], dtype=ScalarType), corner_dofs, V_u)

bcs_u = [bc_corner]

# Define pressure points at z=0 (non-dimensional)
crater_radius = 5e3 / L_ref  # 5 km / 100 km = 0.05
pressure_radius = 4e3 / L_ref  # 4 km / 100 km = 0.04
num_pressure_points = 5
pressure_points = []
for i in range(num_pressure_points):
    theta = 2 * np.pi * i / num_pressure_points
    x = pressure_radius * np.cos(theta)
    y = pressure_radius * np.sin(theta)
    pressure_points.append((x, y, 0.0))

# Tag pressure points
bottom_facets = mesh.locate_entities_boundary(domain, domain.topology.dim - 1, lambda x: np.isclose(x[2], 0.0, atol=1e-5))

domain.topology.create_connectivity(domain.topology.dim - 1, 0)
facet_to_vertex = domain.topology.connectivity(domain.topology.dim - 1, 0)

vertices = domain.geometry.x
centroids = np.zeros((len(bottom_facets), 3), dtype=np.float64)
for i, facet in enumerate(bottom_facets):
    vertex_indices = facet_to_vertex.links(facet)
    centroid = np.mean(vertices[vertex_indices], axis=0)
    centroids[i] = centroid

def point_load_marker(x):
    tol = 1e3 / L_ref  # 1 km / 100 km = 0.01
    tags = np.zeros(x.shape[0], dtype=np.int32)
    for i, point in enumerate(pressure_points):
        distances = np.sqrt((x[:, 0] - point[0])**2 + (x[:, 1] - point[1])**2 + (x[:, 2] - point[2])**2)
        tags[distances < tol] = i + 1
    return tags

facet_tags = point_load_marker(centroids)
facet_tag = mesh.meshtags(domain, domain.topology.dim - 1, bottom_facets, facet_tags)

# Debug pressure point tagging with global sum
tagged_facets_per_point = [np.sum(facet_tag.values == i + 1) for i in range(num_pressure_points)]
global_tagged_facets = [MPI.COMM_WORLD.allreduce(count, op=MPI.SUM) for count in tagged_facets_per_point]
total_tagged = sum(global_tagged_facets)
print(f"Total tagged facets across all ranks: {total_tagged}", flush=True)
for i, count in enumerate(global_tagged_facets):
    print(f"Pressure point {i+1}: {count} tagged facets (global)", flush=True)

# Define measures
ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tag)
dx = ufl.Measure("dx", domain=domain)

# Strain and stress (non-dimensional)
def epsilon(u):
    return ufl.sym(ufl.grad(u))

def stress(u, phi):
    g = (1 - phi)**2 + 1e-6
    return g * (lambda_ * ufl.tr(epsilon(u)) * ufl.Identity(3) + 2 * mu * epsilon(u))

# Elastic energy
psi_density = 0.5 * ufl.inner(stress(u, phi), epsilon(u))
psi = psi_density * dx

# Fracture energy
fracture_energy_density = Gc * (0.5 / l0 * phi**2 + 0.5 * l0 * ufl.inner(ufl.grad(phi), ufl.grad(phi)))
fracture_energy = fracture_energy_density * dx

# External work from pressure (apply upward)
pressure = fem.Constant(domain, ScalarType(0.0))
traction = -pressure * ufl.FacetNormal(domain)
has_tagged_facets = [np.any(facet_tag.values == i + 1) for i in range(num_pressure_points)]
global_has_tagged_facets = [MPI.COMM_WORLD.allreduce(1 if has else 0, op=MPI.SUM) > 0 for has in has_tagged_facets]
external_work_terms = []
for i in range(num_pressure_points):
    if global_has_tagged_facets[i]:
        external_work_terms.append(ufl.inner(traction, u) * ds(i + 1))
external_work = sum(external_work_terms) if external_work_terms else fem.Constant(domain, ScalarType(0.0)) * ufl.inner(u, u) * dx
print(f"External work terms: {len(external_work_terms)} (should be {num_pressure_points} if pressure is applied)", flush=True)
print(f"Global has tagged facets: {global_has_tagged_facets}", flush=True)

# Total energy
energy = psi + fracture_energy - external_work

# Variational forms
F_u = ufl.derivative(energy, u, u_t)
F_phi = ufl.derivative(energy, phi, phi_t)

# Irreversibility constraint
phi_prev = Function(V_phi)
phi_prev.x.array[:] = phi.x.array

# Nonlinear problems
print("Setting up nonlinear problems...", flush=True)
problem_u = NonlinearProblem(F_u, u, bcs=bcs_u)
problem_phi = NonlinearProblem(F_phi, phi)
MPI.COMM_WORLD.Barrier()

# Newton solvers
print("Configuring solvers...", flush=True)
solver_u = NewtonSolver(MPI.COMM_WORLD, problem_u)
solver_u.rtol = 1e-4
solver_u.atol = 1e-4
solver_u.max_it = 500
solver_u.convergence_criterion = "incremental"
ksp = solver_u.krylov_solver
ksp.setType("gmres")
ksp.getPC().setType("hypre")
options = Options()
options.setValue("pc_hypre_boomeramg_strong_threshold", 0.7)
options.setValue("pc_hypre_boomeramg_coarsen_type", "HMIS")
options.setValue("pc_hypre_boomeramg_interp_type", "ext+i")
ksp.getPC().setFromOptions()
ksp.setTolerances(rtol=1e-4, atol=1e-3, max_it=5000)
ksp.setMonitor(lambda ksp, i, r: print(f"  Displacement KSP iteration {i}, residual norm {r}, RSS={psutil.Process().memory_info().rss/1024**2:.2f} MB", flush=True))

solver_phi = NewtonSolver(MPI.COMM_WORLD, problem_phi)
solver_phi.rtol = 1e-6
solver_phi.atol = 1e-6
solver_phi.max_it = 500
solver_phi.convergence_criterion = "incremental"
ksp = solver_phi.krylov_solver
ksp.setType("gmres")
ksp.getPC().setType("hypre")
ksp.setTolerances(rtol=1e-4, atol=1e-4, max_it=2000)
ksp.setMonitor(lambda ksp, i, r: print(f"  Phase-field KSP iteration {i}, residual norm {r}, RSS={psutil.Process().memory_info().rss/1024**2:.2f} MB", flush=True))
MPI.COMM_WORLD.Barrier()

# Output setup
output_dir = "~/lunar_fracture/fracture_results_humboldt/"
print(f"Ensuring output directory exists: {output_dir}", flush=True)
output_dir_expanded = os.path.expanduser(output_dir)
if MPI.COMM_WORLD.rank == 0:
    os.makedirs(output_dir_expanded, exist_ok=True)
MPI.COMM_WORLD.Barrier()
print("Writing output files...", flush=True)
u_file = io.XDMFFile(domain.comm, output_dir + "displacement.xdmf", "w")
phi_file = io.XDMFFile(domain.comm, output_dir + "phase_field.xdmf", "w")
stress_file = io.XDMFFile(domain.comm, output_dir + "von_mises_stress.xdmf", "w")

u_file.write_mesh(domain)
phi_file.write_mesh(domain)
stress_file.write_mesh(domain)
MPI.COMM_WORLD.Barrier()

# Von Mises stress computation
V_stress = fem.functionspace(domain, ("DG", 0))
stress_expr = fem.Expression(ufl.sqrt(3/2 * ufl.inner(ufl.dev(stress(u, phi)), ufl.dev(stress(u, phi)))), V_stress.element.interpolation_points())
von_mises = Function(V_stress)

# Time stepping
print("Starting time-stepping loop...", flush=True)
for n in range(num_steps):
    t = (n + 1) * dt
    if n < pressure_ramp_steps:
        pressure_factor = initial_pressure_factor + (1.0 - initial_pressure_factor) * (n / pressure_ramp_steps)
    else:
        pressure_factor = 1.0
    pressure_value = max_pressure * t * pressure_factor
    pressure.value = pressure_value

    print(f"Step {n+1}/{num_steps}, Pressure: {pressure_value:.2e}, dt={dt:.4f}", flush=True)
    print(f"External work terms: {len(external_work_terms)} (should be {num_pressure_points} if pressure is applied)", flush=True)

    # Solve displacement
    iterations_u, converged_u = solver_u.solve(u)
    print(f"Displacement solver: Converged={converged_u}, Iterations={iterations_u}", flush=True)

    # Update phase-field with irreversibility
    phi_prev.x.array[:] = phi.x.array
    iterations_phi, converged_phi = solver_phi.solve(phi)
    print(f"Phase-field solver: Converged={converged_phi}, Iterations={iterations_phi}", flush=True)
    phi.x.array[:] = np.maximum(phi.x.array, phi_prev.x.array)
    phi.x.array[:] = np.minimum(phi.x.array, 1.0)

    # Compute global phase-field statistics
    phi_array = phi.x.array
    min_phi = MPI.COMM_WORLD.allreduce(phi_array.min(), op=MPI.MIN)
    max_phi = MPI.COMM_WORLD.allreduce(phi_array.max(), op=MPI.MAX)
    sum_phi = MPI.COMM_WORLD.allreduce(phi_array.sum(), op=MPI.SUM)
    n_dofs = MPI.COMM_WORLD.allreduce(len(phi_array), op=MPI.SUM)
    mean_phi = sum_phi / n_dofs
    sum_phi2 = MPI.COMM_WORLD.allreduce(np.sum(phi_array**2), op=MPI.SUM)
    mean_phi2 = sum_phi2 / n_dofs
    std_phi = np.sqrt(max(mean_phi2 - mean_phi**2, 0.0))
    print(f"Step {n+1} Phase-field: Min={min_phi:.2e}, Max={max_phi:.2e}, Mean={mean_phi:.2e}, Std={std_phi:.2e}", flush=True)

    # Warnings for slow or uniform evolution
    if max_phi < 0.1:
        print("Warning: Phase-field evolution is too slow (max phi < 0.1).", flush=True)
    if std_phi < 1e-5:
        print("Warning: Phase-field is evolving uniformly (std < 1e-5).", flush=True)

    # Output every 5 steps
    if (n + 1) % 5 == 0:
        u_file.write_function(u, t)
        phi_file.write_function(phi, t)
        von_mises.interpolate(stress_expr)
        stress_file.write_function(von_mises, t)

    print(f"Memory usage at step {n+1}: RSS={psutil.Process().memory_info().rss/1024**2:.2f} MB, VMS={psutil.Process().memory_info().vms/1024**2:.2f} MB", flush=True)

print("Simulation completed.", flush=True)

u_file.close()
phi_file.close()
stress_file.close()
