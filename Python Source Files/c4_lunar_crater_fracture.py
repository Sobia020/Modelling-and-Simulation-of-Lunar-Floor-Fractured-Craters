from dolfin import *
import numpy as np

# Parameters
length = 100000  # 100 km
height = 20000   # 20 km
nx, ny = 200, 40  # Refined mesh
E = 7e10  # Young's Modulus (Pa)
nu = 0.27  # Poisson's Ratio
rho = 3000  # Density (kg/m^3)
k = 1e6  # Stiffness for side boundaries
G_c = 5e3  # Fracture energy (N/m)
l_0 = 100  # Length scale for phase-field (m)
eta = 0.2  # Regularization parameter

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

# Debugging: Save boundaries
with XDMFFile("boundaries.xdmf") as file:
    file.write(boundaries)

# Define function spaces
V = VectorFunctionSpace(mesh, 'P', 2)
Q = FunctionSpace(mesh, 'P', 1)

# Dirichlet BC on bottom (fix vertical displacement)
def bottom_boundary(x, on_boundary):
    return on_boundary and near(x[1], 0)

bc = DirichletBC(V.sub(1), Constant(0.0), bottom_boundary)  # Fix u_y only
bcs = [bc]

# Define functions for solutions
u = Function(V, name="Displacement")
phi = Function(Q, name="PhaseField")

# Initialize phase-field with a defect at the top center
class InitialDefect(UserExpression):
    def eval(self, value, x):
        if abs(x[0] - length/2) < 500 and abs(x[1] - height) < 500:  # 0.5 km x 0.5 km defect
            value[0] = 0.8
        else:
            value[0] = 0.0
    
    def value_shape(self):
        return ()

phi.interpolate(InitialDefect(degree=2))

# Initialize displacement to zero
u.interpolate(Constant((0, 0)))

# Lame parameters
mu = E / (2 * (1 + nu))
lambda_ = E * nu / ((1 + nu) * (1 - 2 * nu))

# Stress tensor
def sigma(u):
    return 2 * mu * sym(grad(u)) + lambda_ * tr(sym(grad(u))) * Identity(2)

# Elastic energy density
def psi_e(u):
    eps = sym(grad(u))
    return lambda_ / 2 * (tr(eps)**2) + mu * inner(eps, eps)

# Degradation function with regularization
def g(phi):
    return (1 - phi)**2 + eta

# Body force (include gravity for lunar conditions)
g_lunar = 1.625  # Lunar gravity (m/s^2)
f = Constant((0, -rho * g_lunar))  # Gravity acting downward

# Magmatic pressure (gradual increase from 1e3 to 5e7 Pa)
class MagmaticPressure(UserExpression):
    def __init__(self, pressure=1e3, **kwargs):
        super().__init__(**kwargs)
        self.pressure = pressure
    
    def eval(self, value, x):
        sigma = length / 1.5
        value[0] = 0
        value[1] = self.pressure * np.exp(-((x[0] - length/2)**2) / (2 * sigma**2))
    
    def value_shape(self):
        return (2,)

# Load stepping
num_steps = 40  # Increased to 40 steps
p_start = 1e3   # 0.001 MPa
p_end = 5e7     # 50 MPa
p_step = (p_end - p_start) / (num_steps - 1)

# Initialize history variable for irreversibility
phi_n = Function(Q)
phi_n.assign(phi)

# Save results incrementally
u_file = File("fracture_results/displacement.pvd")
phi_file = File("fracture_results/phase_field.pvd")
stress_file = File("fracture_results/von_mises_stress.pvd")

for step in range(num_steps):
    p = p_start + step * p_step
    print(f"Load step {step + 1}/{num_steps}, pressure = {p} Pa")
    
    T_p = MagmaticPressure(pressure=p, degree=2)
    
    # Debug: Check total force
    total_force = assemble(dot(T_p, Constant((0, 1))) * ds(1))
    print(f"Total force on bottom boundary: {total_force} N")

    # Minimal staggered scheme: 2 iterations
    for stag_iter in range(2):
        # Solve displacement
        v = TestFunction(V)
        F_u = inner(g(phi) * sigma(u), grad(v)) * dx + k * inner(u, v) * ds(2) - dot(f, v) * dx - dot(T_p, v) * ds(1)

        J_u = derivative(F_u, u)
        problem_u = NonlinearVariationalProblem(F_u, u, bcs, J_u)
        solver_u = NonlinearVariationalSolver(problem_u)
        solver_u.parameters["nonlinear_solver"] = "newton"
        solver_u.parameters["newton_solver"]["linear_solver"] = "mumps"
        solver_u.parameters["newton_solver"]["relaxation_parameter"] = 0.01  # Further reduced
        solver_u.parameters["newton_solver"]["absolute_tolerance"] = 1000.0
        solver_u.parameters["newton_solver"]["relative_tolerance"] = 1e-2  # Loosened
        solver_u.parameters["newton_solver"]["report"] = True
        solver_u.parameters["newton_solver"]["maximum_iterations"] = 100  # Increased
        solver_u.solve()

        # Solve phase-field
        q = TestFunction(Q)
        psi = psi_e(u)
        F_phi = ((G_c / l_0 * phi + 2 * psi * phi) * q + G_c * l_0 * dot(grad(phi), grad(q)) - 2 * psi * q) * dx

        J_phi = derivative(F_phi, phi)
        problem_phi = NonlinearVariationalProblem(F_phi, phi, J=J_phi)
        solver_phi = NonlinearVariationalSolver(problem_phi)
        solver_phi.parameters["nonlinear_solver"] = "newton"
        solver_phi.parameters["newton_solver"]["linear_solver"] = "mumps"
        solver_phi.parameters["newton_solver"]["relaxation_parameter"] = 0.01  # Further reduced
        solver_phi.parameters["newton_solver"]["absolute_tolerance"] = 1000.0
        solver_phi.parameters["newton_solver"]["relative_tolerance"] = 1e-2  # Loosened
        solver_phi.parameters["newton_solver"]["report"] = True
        solver_phi.parameters["newton_solver"]["maximum_iterations"] = 100  # Increased
        solver_phi.solve()

    # Ensure irreversibility
    phi_new = Function(Q)
    phi_new.assign(phi)
    phi.interpolate(maximum(phi_new, phi_n))
    phi_n.assign(phi)

    # Compute von Mises stress
    V_scalar = FunctionSpace(mesh, 'P', 2)
    stress = sigma(u)
    s = stress - (1/3) * tr(stress) * Identity(2)
    von_Mises = project(sqrt(3 * inner(s, s)), V_scalar, solver_type="cg")
    von_Mises.rename("VonMisesStress", "Von Mises Stress")

    # Save results for this load step
    u_file << (u, step)
    phi_file << (phi, step)
    stress_file << (von_Mises, step)

# Debug: Check final values
stress_min = von_Mises.vector().min()
stress_max = von_Mises.vector().max()
phi_max = phi.vector().max()
u_magnitude = project(sqrt(inner(u, u)), V_scalar, solver_type="cg")
u_max = u_magnitude.vector().max()
print(f"Von Mises stress range: {stress_min} Pa to {stress_max} Pa")
print(f"Max phase-field: {phi_max}")
print(f"Max displacement: {u_max} m")

# Save mesh
mesh_file = File("fracture_results/mesh.pvd")
mesh_file << mesh
