from dolfin import *
import numpy as np

# Parameters (scaled to improve numerical stability)
# Lengths in km, pressures in MPa
radius = 50.0  # 50 km radius
nx, ny = 50, 50  # Coarser mesh for faster runtime
E = 7e4  # Young's Modulus (MPa), originally 7e10 Pa
nu = 0.27  # Poisson's Ratio
rho = 3.0  # Density (kg/m^3 scaled to kg/km^3), originally 3000 kg/m^3
k = 1.0  # Stiffness (MPa/km), originally 1e6 Pa/m
G_c = 5e-3  # Fracture energy (MPa·km), originally 5e3 N/m = 5e-3 MPa·km
l_0 = 0.1  # Length scale (km), originally 100 m
eta = 0.2  # Regularization parameter
damping = 5e-2  # Damping for phase-field stabilization

# Create circular mesh (in km)
mesh = RectangleMesh(Point(-radius, -radius), Point(radius, radius), nx, ny)
coordinates = mesh.coordinates()

# Mark the circular domain
class Circle(SubDomain):
    def inside(self, x, on_boundary):
        r = sqrt(x[0]**2 + x[1]**2)
        return r <= radius + DOLFIN_EPS

domains = MeshFunction("size_t", mesh, mesh.topology().dim())
domains.set_all(0)
circle = Circle()
circle.mark(domains, 1)

# Restrict mesh to the circular domain
mesh = SubMesh(mesh, domains, 1)

# Redefine measures for the new mesh
dx = Measure("dx", domain=mesh)
boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
boundaries.set_all(0)
outer = AutoSubDomain(lambda x, on_boundary: on_boundary and near(sqrt(x[0]**2 + x[1]**2), radius, 0.5))
outer.mark(boundaries, 1)
ds = Measure("ds", domain=mesh, subdomain_data=boundaries)

# Define function spaces
V = VectorFunctionSpace(mesh, 'P', 2)
Q = FunctionSpace(mesh, 'P', 1)

# Dirichlet BC on outer boundary (fix vertical displacement)
def outer_boundary(x, on_boundary):
    return on_boundary and near(sqrt(x[0]**2 + x[1]**2), radius, 0.5)

bc = DirichletBC(V.sub(1), Constant(0.0), outer_boundary)  # Fix u_y only
bcs = [bc]

# Define functions for solutions
u = Function(V, name="Displacement")
phi = Function(Q, name="PhaseField")
phi_n = Function(Q)  # Previous step phase-field for irreversibility

# Initialize phase-field with radial and concentric defects (in km)
class InitialDefect(UserExpression):
    def eval(self, value, x):
        r = sqrt(x[0]**2 + x[1]**2)
        theta = np.arctan2(x[1], x[0])
        value[0] = 0.0
        # Radial defects (4 lines at 0, 90, 180, 270 degrees)
        for angle in [0, np.pi/2, np.pi, 3*np.pi/2]:
            if r < 20.0 and abs(theta - angle) < 0.05:  # 20 km long, narrow
                value[0] = 0.8
        # Concentric defect (ring at r = 10 km)
        if abs(r - 10.0) < 0.5:  # 10 km radius, 0.5 km wide
            value[0] = 0.8

    def value_shape(self):
        return ()

phi.interpolate(InitialDefect(degree=2))
phi_n.assign(phi)  # Initialize previous step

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
g_lunar = 1.625e-6  # Lunar gravity (km/s^2), originally 1.625 m/s^2
f = Constant((0, -rho * g_lunar))  # Gravity acting downward

# Magmatic pressure (upward, Gaussian distribution from center)
class MagmaticPressure(UserExpression):
    def __init__(self, pressure=1.0, **kwargs):
        super().__init__(**kwargs)
        self.pressure = pressure

    def eval(self, value, x):
        r = sqrt(x[0]**2 + x[1]**2)
        sigma = radius / 1.5
        value[0] = 0
        value[1] = self.pressure * np.exp(-(r**2) / (2 * sigma**2))

    def value_shape(self):
        return (2,)

# Load stepping (in MPa)
num_steps = 40  # Reduced for faster runtime
p_start = 1e-6  # 1 Pa = 1e-6 MPa
p_end = 20.0    # Maximum pressure
p_step = (p_end - p_start) / (num_steps - 1)

# Save results incrementally
u_file = File("fracture_results/displacement.pvd")
phi_file = File("fracture_results/phase_field.pvd")
stress_file = File("fracture_results/von_mises_stress.pvd")

for step in range(num_steps):
    p = p_start + step * p_step
    print(f"Load step {step + 1}/{num_steps}, pressure = {p} MPa")

    T_p = MagmaticPressure(pressure=p, degree=2)

    # Debug: Check total force
    total_force = assemble(dot(T_p, Constant((0, 1))) * dx)
    print(f"Total force on domain: {total_force} MPa·km")

    # Staggered scheme: Limit to 5 iterations for stability
    for stag_iter in range(5):
        # Solve displacement
        v = TestFunction(V)
        F_u = inner(g(phi) * sigma(u), grad(v)) * dx + k * inner(u, v) * ds(1) - dot(f, v) * dx - dot(T_p, v) * dx

        # Debug: Compute and print initial residual
        F_u_initial = inner(g(phi) * sigma(u), grad(v)) * dx + k * inner(u, v) * ds(1) - dot(f, v) * dx - dot(T_p, v) * dx
        residual_initial = assemble(F_u_initial)
        for bc in bcs:
            bc.apply(residual_initial)
        initial_residual_norm = norm(residual_initial, 'l2')
        print(f"Initial residual norm for displacement solve (step {step + 1}, stag_iter {stag_iter + 1}): {initial_residual_norm}")

        J_u = derivative(F_u, u)
        problem_u = NonlinearVariationalProblem(F_u, u, bcs, J_u)
        solver_u = NonlinearVariationalSolver(problem_u)
        solver_u.parameters["nonlinear_solver"] = "newton"
        solver_u.parameters["newton_solver"]["linear_solver"] = "mumps"
        solver_u.parameters["newton_solver"]["relaxation_parameter"] = 0.1
        solver_u.parameters["newton_solver"]["absolute_tolerance"] = 1.0
        solver_u.parameters["newton_solver"]["relative_tolerance"] = 2e-1
        solver_u.parameters["newton_solver"]["report"] = True
        solver_u.parameters["newton_solver"]["maximum_iterations"] = 300
        solver_u.solve()

        # Solve phase-field with damping
        q = TestFunction(Q)
        psi = psi_e(u)
        F_phi = ((G_c / l_0 * phi + 2 * psi * phi) * q + G_c * l_0 * dot(grad(phi), grad(q)) - 2 * psi * q) * dx + damping * inner(phi - phi_n, q) * dx
        J_phi = derivative(F_phi, phi)
        problem_phi = NonlinearVariationalProblem(F_phi, phi, J=J_phi)
        solver_phi = NonlinearVariationalSolver(problem_phi)
        solver_phi.parameters["nonlinear_solver"] = "newton"
        solver_phi.parameters["newton_solver"]["linear_solver"] = "mumps"
        solver_phi.parameters["newton_solver"]["relaxation_parameter"] = 0.1
        solver_phi.parameters["newton_solver"]["absolute_tolerance"] = 1.0
        solver_phi.parameters["newton_solver"]["relative_tolerance"] = 2e-1
        solver_phi.parameters["newton_solver"]["report"] = True
        solver_phi.parameters["newton_solver"]["maximum_iterations"] = 300
        solver_phi.solve()

    # Enforce irreversibility using projection
    phi_new = Function(Q)
    phi_new.assign(phi)
    phi_temp = project(conditional(lt(phi_new, phi_n), phi_n, phi_new), Q, solver_type="cg")
    phi.assign(phi_temp)

    # Debug: Check phi values for irreversibility
    phi_min = phi.vector().min()
    phi_max = phi.vector().max()
    print(f"Phi range after irreversibility (step {step + 1}): {phi_min} to {phi_max}")

    phi_n.assign(phi)

    # Compute von Mises stress
    V_scalar = FunctionSpace(mesh, 'P', 2)
    stress = sigma(u)
    s = stress - (1/3) * tr(stress) * Identity(2)
    von_Mises = project(sqrt(3 * inner(s, s)), V_scalar, solver_type="cg")
    von_Mises.rename("VonMisesStress", "Von Mises Stress")

    # Save results every 5 steps to reduce I/O overhead
    if step % 5 == 0:
        u_file << (u, step)
        phi_file << (phi, step)
        stress_file << (von_Mises, step)

# Debug: Check final values
stress_min = von_Mises.vector().min()
stress_max = von_Mises.vector().max()
phi_max = phi.vector().max()
u_magnitude = project(sqrt(inner(u, u)), V_scalar, solver_type="cg")
u_max = u_magnitude.vector().max()
print(f"Von Mises stress range: {stress_min} MPa to {stress_max} MPa")
print(f"Max phase-field: {phi_max}")
print(f"Max displacement: {u_max} km")

# Save mesh
mesh_file = File("fracture_results/mesh.pvd")
mesh_file << mesh
