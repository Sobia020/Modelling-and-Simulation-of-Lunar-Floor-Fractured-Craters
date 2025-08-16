from dolfin import *
import numpy as np

# Parameters
length = 100000
height = 20000
nx, ny = 400, 80
E = 5e7
nu = 0.25
k = 1e5
G_c = 1e3  # Fracture toughness (N/m)
l_0 = 500  # Length scale (m)

# Create rectangular mesh
mesh = RectangleMesh(Point(0, 0), Point(length, height), nx, ny)

# Mark boundaries
boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
boundaries.set_all(0)
bottom = AutoSubDomain(lambda x, on_boundary: on_boundary and near(x[1], 0))
bottom.mark(boundaries, 1)
sides = AutoSubDomain(lambda x, on_boundary: on_boundary and (near(x[0], 0) or near(x[0], length)))
sides.mark(boundaries, 2)
ds = Measure("ds", domain=mesh, subdomain_data=boundaries)

# Define function spaces
V = VectorFunctionSpace(mesh, 'P', 2)  # Displacement
Q = FunctionSpace(mesh, 'P', 1)  # Phase-field

# Define Dirichlet boundary conditions (fix bottom corners)
def bottom_corners(x, on_boundary):
    return on_boundary and near(x[1], 0) and (near(x[0], 0) or near(x[0], length))

bc = DirichletBC(V, Constant((0, 0)), bottom_corners, method="pointwise")
bcs = [bc]

# Define trial and test functions
u = TrialFunction(V)
v = TestFunction(V)
phi = TrialFunction(Q)
q = TestFunction(Q)

# Lame parameters
mu = E / (2 * (1 + nu))
lambda_ = E * nu / ((1 + nu) * (1 - 2 * nu))

# Stress tensor (without degradation for now)
def sigma(u):
    return 2 * mu * sym(grad(u)) + lambda_ * tr(sym(grad(u))) * Identity(2)

# Elastic energy density
def psi_e(u):
    eps = sym(grad(u))
    return lambda_ / 2 * (tr(eps)**2) + mu * inner(eps, eps)

# Degradation function
def g(phi):
    return (1 - phi)**2

# Define functions for solutions
u_n = Function(V, name="Displacement")
phi_n = Function(Q, name="PhaseField")
u = Function(V, name="Displacement")
phi = Function(Q, name="PhaseField")

# Initialize phase-field (0 = intact)
phi_n.assign(Constant(0.0))

# Body force (none)
f = Constant((0, 0))

# Gaussian pressure (increased to 1e7 Pa)
class Pressure(UserExpression):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def eval(self, value, x):
        sigma = length / 1.5
        value[0] = 0
        value[1] = 1e7 * np.exp(-((x[0] - length/2)**2) / (2 * sigma**2))
    
    def value_shape(self):
        return (2,)

T = Pressure(degree=2)

# Load stepping
n_steps = 20
load_factors = np.linspace(0, 1, n_steps + 1)

# Output files
u_file = File("fracture_results/displacement.pvd")
phi_file = File("fracture_results/phase_field.pvd")
stress_file = File("fracture_results/von_mises_stress.pvd")

# Time-stepping loop
V_scalar = FunctionSpace(mesh, 'P', 2)
for step, lf in enumerate(load_factors[1:], 1):
    print(f"Step {step}/{n_steps}, Load factor: {lf}")

    # Update pressure with load factor
    T_lf = Pressure(degree=2)
    T_lf.eval = lambda value, x: (value[0], value[1], sigma := length / 1.5, value[0] := 0, value[1] := lf * 1e7 * np.exp(-((x[0] - length/2)**2) / (2 * sigma**2)))[-2:]

    # Variational forms for displacement (with degradation)
    a_u = inner(g(phi_n) * sigma(u), grad(v)) * dx + k * inner(u, v) * ds(2)
    L_u = dot(f, v) * dx + dot(T_lf, v) * ds(1)

    # Solve displacement
    solve(a_u == L_u, u, bcs, solver_parameters={"linear_solver": "mumps"})

    # Variational form for phase-field
    psi = psi_e(u)
    a_phi = (g(phi) * psi * q + G_c * (phi * q / (2 * l_0) + l_0 * dot(grad(phi), grad(q)))) * dx
    L_phi = (g(phi_n) * psi + G_c * phi_n / (2 * l_0)) * q * dx

    # Solve phase-field
    solve(a_phi == L_phi, phi, solver_parameters={"linear_solver": "mumps"})

    # Update fields
    u_n.assign(u)
    phi_n.assign(phi)

    # Compute von Mises stress (for visualization)
    stress = sigma(u)
    s = stress - (1/3) * tr(stress) * Identity(2)
    von_Mises = project(sqrt(3 * inner(s, s)), V_scalar, solver_type="mumps")
    von_Mises.rename("VonMisesStress", "Von Mises Stress")

    # Save results
    u_file << (u, step)
    phi_file << (phi, step)
    stress_file << (von_Mises, step)

    # Debugging: Print max phase-field and displacement
    phi_max = phi_n.vector().max()
    u_magnitude = project(sqrt(inner(u, u)), V_scalar, solver_type="mumps")
    u_max = u_magnitude.vector().max()
    print(f"Max phase-field: {phi_max}")
    print(f"Max displacement: {u_max} m")

# Save mesh for reference
mesh_file = File("fracture_results/mesh.pvd")
mesh_file << mesh
