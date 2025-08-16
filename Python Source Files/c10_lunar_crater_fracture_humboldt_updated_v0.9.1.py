import dolfinx
from dolfinx import fem, mesh, io
from dolfinx.fem import Function, functionspace, Constant, dirichletbc
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
from dolfinx.mesh import create_box, CellType, locate_entities_boundary, meshtags
from mpi4py import MPI
import numpy as np
import ufl
from petsc4py.PETSc import ScalarType
from petsc4py import PETSc

# Add memory usage logging
try:
    import psutil
    import os
    def log_memory_usage(step=""):
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        if MPI.COMM_WORLD.rank == 0:
            print(f"Memory usage {step}: RSS={mem_info.rss / 1024**2:.2f} MB, VMS={mem_info.vms / 1024**2:.2f} MB")
except ImportError:
    def log_memory_usage(step=""):
        if MPI.COMM_WORLD.rank == 0:
            print("Memory usage logging not available (psutil not installed).")

# Print PETSc version for debugging
major, minor, subminor = PETSc.Sys.getVersion()
PETSc.Sys.Print(f"PETSc version: {major}.{minor}.{subminor}")

# Parameters
L_x = 100e3  # Domain width (m), -50 km to 50 km (100 km wide)
L_y = 100e3  # Domain width (m), -50 km to 50 km (100 km wide)
L_z = 10e3   # Depth (m), 0 km to 10 km (10 km deep, surface at z=0)
nx, ny, nz = 50, 50, 10  # Coarser mesh to reduce memory usage
E = 50e9  # Young's modulus (Pa), lunar basalt
nu = 0.25  # Poisson's ratio
Gc = 150  # Adjusted critical energy release rate (N/m)
l0 = 200  # Length scale (m)
p_start = 0.0  # Initial pressure (Pa)
p_end = 10e6  # Final pressure (Pa), 10 MPa
num_steps = 50  # Steps for smaller increments
crater_radius = 5e3  # 5 km radius for pressure application

# Derived material parameters
lambda_ = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))

# Log memory usage before mesh creation
log_memory_usage("before mesh creation")

# Mesh (3D)
print(f"Rank {MPI.COMM_WORLD.rank}: Creating mesh...")
domain = create_box(MPI.COMM_WORLD, [np.array([-L_x/2, -L_y/2, 0]), np.array([L_x/2, L_y/2, L_z])], [nx, ny, nz], CellType.tetrahedron)
if domain.comm.rank == 0:
    print("Mesh created.")

# Log memory usage after mesh creation
log_memory_usage("after mesh creation")

# Function spaces
if domain.comm.rank == 0:
    print("Creating function spaces...")
V = functionspace(domain, ("P", 1))  # Phase-field
V_u = functionspace(domain, ("P", 1, (domain.topology.dim,)))  # Displacement (vector space)
if domain.comm.rank == 0:
    print("Function spaces created.")

# Log memory usage after function spaces
log_memory_usage("after function spaces")

# Functions
if domain.comm.rank == 0:
    print("Defining functions...")
phi = Function(V, name="PhaseField")  # Phase-field
u = Function(V_u, name="Displacement")  # Displacement
phi_old = Function(V)  # Previous phase-field for irreversibility
if domain.comm.rank == 0:
    print("Functions defined.")

# Log memory usage after defining functions
log_memory_usage("after defining functions")

# Initialize phase-field with a Gaussian defect at (x=0, y=0, z=5000)
def initial_phase_field(x):
    r = np.sqrt(x[0]**2 + x[1]**2 + (x[2] - 5000)**2)
    defect = 0.25 * np.exp(-r**2 / (2 * (l0/2)**2))
    return np.minimum(defect, 1.0)

# Apply initial condition and verify
if domain.comm.rank == 0:
    print("Interpolating phase-field...")
phi.interpolate(initial_phase_field)
if domain.comm.rank == 0:
    print("Phase-field interpolated.")
if domain.comm.rank == 0:
    print("Scattering phase-field...")
phi.x.scatter_forward()
if domain.comm.rank == 0:
    print("Phase-field scattered.")
phi_old.x.array[:] = phi.x.array  # Set initial condition for irreversibility
if domain.comm.rank == 0:
    print("Initial condition set for irreversibility.")

# Log memory usage after phase-field initialization
log_memory_usage("after phase-field initialization")

# Compute global statistics for initial condition
if domain.comm.rank == 0:
    print("Computing phase-field statistics...")
phi_array = phi.x.array
phi_min = domain.comm.allreduce(np.min(phi_array), op=MPI.MIN)
phi_max = domain.comm.allreduce(np.max(phi_array), op=MPI.MAX)
phi_sum = domain.comm.allreduce(np.sum(phi_array), op=MPI.SUM)
phi_count = domain.comm.allreduce(len(phi_array), op=MPI.SUM)
phi_mean = phi_sum / phi_count
phi_sq_sum = domain.comm.allreduce(np.sum(phi_array**2), op=MPI.SUM)
phi_std = np.sqrt(phi_sq_sum / phi_count - phi_mean**2)
if domain.comm.rank == 0:
    print(f"Initial phase-field: Min={phi_min:.2e}, Max={phi_max:.2e}, Mean={phi_mean:.2e}, Std={phi_std:.2e}")
    non_zero_count = np.sum(phi_array > 0.0)
    print(f"Number of non-zero phase-field values: {non_zero_count} out of {len(phi_array)}")

# Boundary conditions for displacement
def bottom_boundary(x):
    return np.isclose(x[2], 0, atol=1e-5)

bottom_facets = locate_entities_boundary(domain, domain.topology.dim - 1, bottom_boundary)
bottom_dofs = fem.locate_dofs_topological(V_u, domain.topology.dim - 1, bottom_facets)
u_bottom = Constant(domain, (0.0, 0.0, 0.0))
bc_bottom = dirichletbc(u_bottom, bottom_dofs, V_u)

def left_boundary(x):
    return np.isclose(x[0], -L_x/2, atol=1e-5)

left_facets = locate_entities_boundary(domain, domain.topology.dim - 1, left_boundary)
left_dofs_x = fem.locate_dofs_topological(V_u.sub(0), domain.topology.dim - 1, left_facets)
bc_left = dirichletbc(ScalarType(0.0), left_dofs_x, V_u.sub(0))

def right_boundary(x):
    return np.isclose(x[0], L_x/2, atol=1e-5)

right_facets = locate_entities_boundary(domain, domain.topology.dim - 1, right_boundary)
right_dofs_x = fem.locate_dofs_topological(V_u.sub(0), domain.topology.dim - 1, right_facets)
bc_right = dirichletbc(ScalarType(0.0), right_dofs_x, V_u.sub(0))

def front_boundary(x):
    return np.isclose(x[1], -L_y/2, atol=1e-5)

front_facets = locate_entities_boundary(domain, domain.topology.dim - 1, front_boundary)
front_dofs_y = fem.locate_dofs_topological(V_u.sub(1), domain.topology.dim - 1, front_facets)
bc_front = dirichletbc(ScalarType(0.0), front_dofs_y, V_u.sub(1))

def back_boundary(x):
    return np.isclose(x[1], L_y/2, atol=1e-5)

back_facets = locate_entities_boundary(domain, domain.topology.dim - 1, back_boundary)
back_dofs_y = fem.locate_dofs_topological(V_u.sub(1), domain.topology.dim - 1, back_facets)
bc_back = dirichletbc(ScalarType(0.0), back_dofs_y, V_u.sub(1))

bcs_u = [bc_bottom, bc_left, bc_right, bc_front, bc_back]

# Define measures
def top_boundary(x):
    return np.isclose(x[2], L_z, atol=1e-5)

def crater_boundary(x):
    return (np.isclose(x[2], L_z, atol=1e-5)) & (np.sqrt(x[0]**2 + x[1]**2) <= crater_radius)

top_facets = locate_entities_boundary(domain, domain.topology.dim - 1, top_boundary)
crater_facets = locate_entities_boundary(domain, domain.topology.dim - 1, crater_boundary)

# Create tags array: 1 for top boundary, 2 for crater region
top_tags = np.ones(len(top_facets), dtype=np.int32)
crater_indices = np.isin(top_facets, crater_facets)
top_tags[crater_indices] = 2
top_boundary_tag = meshtags(domain, domain.topology.dim - 1, top_facets, top_tags)

ds = ufl.Measure("ds", domain=domain, subdomain_data=top_boundary_tag)
dx = ufl.Measure("dx", domain=domain)

# Pressure loading at crater region (z=L_z, within crater radius)
p = Constant(domain, p_start)
n = ufl.FacetNormal(domain)
traction = -p * n

# Strain and stress
def epsilon(u):
    return ufl.sym(ufl.grad(u))

def stress(u, phi):
    g = (1 - phi)**2 + 1e-6  # Adjusted degradation function
    sigma = g * (lambda_ * ufl.tr(epsilon(u)) * ufl.Identity(3) + 2 * mu * epsilon(u))
    return sigma

# Energy functional
psi = 0.5 * ufl.inner(stress(u, phi), epsilon(u)) * dx
phi_grad = ufl.grad(phi)
fracture_energy = Gc * (0.5 / l0 * (phi**2) * dx + 0.5 * l0 * ufl.inner(phi_grad, phi_grad) * dx)
external_work = ufl.inner(traction, u) * ds(2)  # Apply pressure only on crater region
energy = psi + fracture_energy - external_work

# Variational forms
du = ufl.TrialFunction(V_u)
v = ufl.TestFunction(V_u)
F_u = ufl.derivative(energy, u, v)
problem_u = NonlinearProblem(F_u, u, bcs=bcs_u)

dphi = ufl.TrialFunction(V)
q = ufl.TestFunction(V)
F_phi = ufl.derivative(energy, phi, q)
penalty = 1e-4
F_phi += -penalty * ufl.inner(ufl.min_value(phi - phi_old, 0), q) * dx
problem_phi = NonlinearProblem(F_phi, phi)

# Output files
xdmf_phi = io.XDMFFile(domain.comm, "fracture_results_humboldt/phase_field.xdmf", "w")
xdmf_u = io.XDMFFile(domain.comm, "fracture_results_humboldt/displacement.xdmf", "w")
xdmf_stress = io.XDMFFile(domain.comm, "fracture_results_humboldt/von_mises_stress.xdmf", "w")

xdmf_phi.write_mesh(domain)
xdmf_u.write_mesh(domain)
xdmf_stress.write_mesh(domain)

# Von Mises stress computation
sigma = stress(u, phi)
sigma_dev = sigma - (1/3) * ufl.tr(sigma) * ufl.Identity(3)  # Adjusted for 3D
von_mises = Function(V, name="VonMisesStress")
von_mises_expr = ufl.sqrt(3/2 * ufl.inner(sigma_dev, sigma_dev))

# Create solvers
solver_u = NewtonSolver(MPI.COMM_WORLD, problem_u)
solver_u.rtol = 1e-4
solver_u.atol = 1e-4
solver_u.max_it = 500
solver_u.convergence_criterion = "incremental"
ksp = solver_u.krylov_solver
ksp.setType("gmres")
ksp.getPC().setType("hypre")
ksp.getPC().setHYPREType("ams")
ksp.setTolerances(rtol=1e-6, atol=1e-6, max_it=2000)
ksp.setMonitor(lambda ksp, i, r: print(f"  Displacement KSP iteration {i}, residual norm {r}"))
pc = ksp.getPC()
opts = PETSc.Options()
opts.setValue("pc_hypre_ams_cycle_type", 1)
opts.setValue("pc_hypre_ams_tol", 1e-8)
pc.setFromOptions()

solver_phi = NewtonSolver(MPI.COMM_WORLD, problem_phi)
solver_phi.rtol = 1e-6
solver_phi.atol = 1e-6
solver_phi.max_it = 1000
solver_phi.convergence_criterion = "incremental"
ksp_phi = solver_phi.krylov_solver
ksp_phi.setType("gmres")
ksp_phi.getPC().setType("ilu")
ksp_phi.setTolerances(rtol=1e-8, atol=1e-8, max_it=1000)
ksp_phi.setMonitor(lambda ksp, i, r: print(f"  Phase-field KSP iteration {i}, residual norm {r}"))

# Log memory usage before time-stepping
log_memory_usage("before time-stepping")

# Fixed time-stepping with continuation
t = 0.0
dt = 1.0 / num_steps  # Fixed dt = 0.02
for step in range(num_steps):
    t += dt
    p.value = p_start + (p_end - p_start) * t

    if domain.comm.rank == 0:
        print(f"Step {step + 1}/{num_steps}, Pressure: {p.value:.2e} Pa, dt={dt:.4f}")

    # Add MPI barrier to ensure synchronization
    domain.comm.Barrier()

    # Solve displacement
    if domain.comm.rank == 0:
        print("Solving displacement...")
    iterations, converged = solver_u.solve(u)
    u.x.scatter_forward()
    if domain.comm.rank == 0:
        print(f"Displacement solver: Converged={converged}, Iterations={iterations}")
    if not converged:
        raise RuntimeError("Displacement solver did not converge.")

    # Solve phase-field
    if domain.comm.rank == 0:
        print("Solving phase-field...")
    iterations, converged = solver_phi.solve(phi)
    phi.x.scatter_forward()
    if domain.comm.rank == 0:
        print(f"Phase-field solver: Converged={converged}, Iterations={iterations}")
    if not converged:
        raise RuntimeError("Phase-field solver did not converge.")

    # Project phase-field to [0, 1]
    phi.x.array[:] = np.clip(phi.x.array, 0.0, 1.0)

    # Compute global statistics for phase-field (every step)
    phi_array = phi.x.array
    phi_min = domain.comm.allreduce(np.min(phi_array), op=MPI.MIN)
    phi_max = domain.comm.allreduce(np.max(phi_array), op=MPI.MAX)
    phi_sum = domain.comm.allreduce(np.sum(phi_array), op=MPI.SUM)
    phi_count = domain.comm.allreduce(len(phi_array), op=MPI.SUM)
    phi_mean = phi_sum / phi_count
    phi_sq_sum = domain.comm.allreduce(np.sum(phi_array**2), op=MPI.SUM)
    phi_std = np.sqrt(phi_sq_sum / phi_count - phi_mean**2)
    if domain.comm.rank == 0:
        print(f"Step {step + 1} Phase-field: Min={phi_min:.2e}, Max={phi_max:.2e}, Mean={phi_mean:.2e}, Std={phi_std:.2e}")

    # Check if phi is evolving too slowly
    if phi_max < 0.1 and step > 0:
        print("Warning: Phase-field evolution is too slow (max phi < 0.1). Consider adjusting Gc or initial defect.")

    # Check for uniform phi growth
    if phi_std < 1e-5:
        print("Warning: Phase-field is evolving uniformly (std < 1e-5). Consider refining mesh or adjusting l0.")

    # Update irreversibility
    phi_old.x.array[:] = np.maximum(phi_old.x.array, phi.x.array)

    # Compute Von Mises stress
    von_mises.interpolate(fem.Expression(von_mises_expr, V.element.interpolation_points()))

    # Log memory usage every 5 steps
    if (step + 1) % 5 == 0:
        log_memory_usage(f"at step {step + 1}")

    # Write results every 5 steps to reduce I/O
    if (step + 1) % 5 == 0:
        if domain.comm.rank == 0:
            print("Writing output...")
        xdmf_phi.write_function(phi, t)
        xdmf_u.write_function(u, t)
        xdmf_stress.write_function(von_mises, t)

xdmf_phi.close()
xdmf_u.close()
xdmf_stress.close()

if domain.comm.rank == 0:
    print("Simulation completed.")
