import dolfinx
from dolfinx import fem, mesh, io, plot
from dolfinx.fem import Function, functionspace, Constant, dirichletbc
from dolfinx.mesh import create_rectangle, CellType
from mpi4py import MPI
import numpy as np
import ufl
from petsc4py.PETSc import ScalarType

# Parameters
L_x = 100e3  # Domain width (m), -50 km to 50 km
L_z = 10e3   # Domain height (m), 0 to 10 km
nx, nz = 400, 40  # Mesh resolution (refined to resolve length scale)
E = 50e9  # Young's modulus (Pa), lunar basalt
nu = 0.25  # Poisson's ratio
Gc = 1e3  # Critical energy release rate (N/m)
l0 = 1e3  # Length scale (m), 1 km
p_start = 0.0  # Initial pressure (Pa)
p_end = 10e6  # Final pressure (Pa), 10 MPa
num_steps = 20  # Number of steps (increased for better propagation)

# Derived material parameters
lambda_ = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))

# Mesh
domain = create_rectangle(MPI.COMM_WORLD, [np.array([-L_x/2, 0]), np.array([L_x/2, L_z])], [nx, nz], CellType.triangle)

# Function spaces
V = functionspace(domain, ("P", 1))  # Phase-field (updated for dolfinx 0.9.0)
V_u = functionspace(domain, ("P", 1, (domain.topology.dim,)))  # Displacement (vector space)

# Functions
phi = Function(V, name="PhaseField")  # Phase-field
u = Function(V_u, name="Displacement")  # Displacement
phi_old = Function(V)  # Previous phase-field for irreversibility

# Initialize phase-field with a defect at (x=0, z=7000)
def initial_phase_field(x):
    r = np.sqrt(x[0]**2 + (x[1] - 7000)**2)
    return np.exp(-r**2 / (2 * (l0/4)**2))  # Gaussian defect, width ~l0/4

phi.interpolate(initial_phase_field)
phi_old.x.array[:] = phi.x.array  # Set initial condition for irreversibility

# Boundary conditions for displacement
# Fix bottom boundary (z=0)
def bottom_boundary(x):
    return np.isclose(x[1], 0, atol=1e-5)

bottom_dofs = fem.locate_dofs_geometrical(V_u, bottom_boundary)
u_bottom = Constant(domain, (0.0, 0.0))
bc_bottom = dirichletbc(u_bottom, bottom_dofs, V_u)

# Fix left boundary (x=-L_x/2) in x-direction
def left_boundary(x):
    return np.isclose(x[0], -L_x/2, atol=1e-5)

left_dofs_x = fem.locate_dofs_geometrical((V_u.sub(0), V_u.sub(0).collapse()[0]), left_boundary)
bc_left = dirichletbc(ScalarType(0), left_dofs_x, V_u.sub(0))

# Fix right boundary (x=L_x/2) in x-direction
def right_boundary(x):
    return np.isclose(x[0], L_x/2, atol=1e-5)

right_dofs_x = fem.locate_dofs_geometrical((V_u.sub(0), V_u.sub(0).collapse()[0]), right_boundary)
bc_right = dirichletbc(ScalarType(0), right_dofs_x, V_u.sub(0))

bcs_u = [bc_bottom, bc_left, bc_right]

# Define measures
ds = ufl.Measure("ds", domain=domain)
dx = ufl.Measure("dx", domain=domain)

# Pressure loading at top boundary (z=L_z)
def top_boundary(x):
    return np.isclose(x[1], L_z, atol=1e-5)

p = Constant(domain, p_start)
n = ufl.FacetNormal(domain)
traction = -p * n  # Pressure acting downward

# Strain and stress
def epsilon(u):
    return ufl.sym(ufl.grad(u))

def stress(u, phi):
    g = (1 - phi)**2 + 1e-6  # Degradation function with small epsilon for stability
    sigma = g * (lambda_ * ufl.tr(epsilon(u)) * ufl.Identity(2) + 2 * mu * epsilon(u))
    return sigma

# Energy functional
psi = 0.5 * ufl.inner(stress(u, phi), epsilon(u)) * dx  # Elastic energy
phi_grad = ufl.grad(phi)
fracture_energy = Gc * (0.5 / l0 * (phi**2) * dx + 0.5 * l0 * ufl.inner(phi_grad, phi_grad) * dx)
external_work = ufl.inner(traction, u) * ds(subdomain_data=top_boundary)

# Total energy
energy = psi + fracture_energy - external_work

# Variational problem for displacement
du = ufl.TrialFunction(V_u)
v = ufl.TestFunction(V_u)
F_u = ufl.derivative(energy, u, v)
problem_u = fem.petsc.NonlinearProblem(F_u, u, bcs=bcs_u)

# Variational problem for phase-field
dphi = ufl.TrialFunction(V)
q = ufl.TestFunction(V)
F_phi = ufl.derivative(energy, phi, q)

# Add irreversibility constraint: phi >= phi_old
F_phi += -ufl.inner(ufl.min_value(phi - phi_old, 0), q) * dx
problem_phi = fem.petsc.NonlinearProblem(F_phi, phi)

# Solver setup
solver_u = fem.petsc.NonlinearVariationalSolver(problem_u)
solver_u.set_bounds(None, None)
solver_phi = fem.petsc.NonlinearVariationalSolver(problem_phi)
solver_phi.set_bounds(phi_old, Constant(domain, 1.0))  # phi >= phi_old, phi <= 1

# Output files
xdmf_phi = io.XDMFFile(domain.comm, "fracture_results_humboldt/phase_field.xdmf", "w")
xdmf_u = io.XDMFFile(domain.comm, "fracture_results_humboldt/displacement.xdmf", "w")
xdmf_stress = io.XDMFFile(domain.comm, "fracture_results_humboldt/von_mises_stress.xdmf", "w")

xdmf_phi.write_mesh(domain)
xdmf_u.write_mesh(domain)
xdmf_stress.write_mesh(domain)

# Von Mises stress computation
sigma = stress(u, phi)
sigma_dev = sigma - (1/2) * ufl.tr(sigma) * ufl.Identity(2)
von_mises = Function(V, name="VonMisesStress")
von_mises_expr = ufl.sqrt(3/2 * ufl.inner(sigma_dev, sigma_dev))

# Time-stepping
t = 0.0
dt = 1.0 / num_steps
for n in range(num_steps):
    t += dt
    p.value = p_start + (p_end - p_start) * t

    print(f"Step {n+1}/{num_steps}, Pressure: {p.value:.2e} Pa")

    # Solve displacement
    solver_u.solve()

    # Solve phase-field
    solver_phi.solve()

    # Update irreversibility
    phi_old.x.array[:] = np.maximum(phi_old.x.array, phi.x.array)

    # Compute Von Mises stress
    von_mises.interpolate(fem.Expression(von_mises_expr, V.element.interpolation_points()))

    # Write results
    xdmf_phi.write_function(phi, t)
    xdmf_u.write_function(u, t)
    xdmf_stress.write_function(von_mises, t)

xdmf_phi.close()
xdmf_u.close()
xdmf_stress.close()

print("Simulation completed.")
