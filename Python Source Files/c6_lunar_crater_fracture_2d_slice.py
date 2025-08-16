from dolfin import *
import numpy as np
import os
import shutil

# Clear previous results in the output directory
output_dir = "fracture_results_slice"
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)  # Remove the directory and all its contents
os.makedirs(output_dir)  # Recreate the empty directory

# Parameters (scaled to improve numerical stability)
radius = 50.0  # Radial extent (x: -50 to 50 km)
depth = 10.0   # Depth of the crater (z: 0 to 10 km)
nx, nz = 200, 40  # Mesh resolution (nx for x, nz for z)
E = 7e4  # Young's Modulus (MPa)
nu = 0.27  # Poisson's Ratio
rho = 3.0  # Density (kg/km^3)
k = 1.0  # Stiffness (MPa/km)
G_c = 5e-3  # Fracture energy (MPa·km)
l_0 = 0.1  # Length scale (km)
eta = 0.2  # Regularization parameter
damping = 5e-2  # Damping for phase-field stabilization

# Create a rectangular mesh (x: radial direction, z: depth)
mesh = RectangleMesh(Point(-radius, 0.0), Point(radius, depth), nx, nz)

# Define measures
dx = Measure("dx", domain=mesh)
boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
boundaries.set_all(0)

# Mark boundaries
bottom = AutoSubDomain(lambda x, on_boundary: on_boundary and near(x[1], 0.0, 0.1))
top = AutoSubDomain(lambda x, on_boundary: on_boundary and near(x[1], depth, 0.1))
sides = AutoSubDomain(lambda x, on_boundary: on_boundary and (near(x[0], -radius, 0.1) or near(x[0], radius, 0.1)))
bottom.mark(boundaries, 1)
top.mark(boundaries, 2)
sides.mark(boundaries, 3)
ds = Measure("ds", domain=mesh, subdomain_data=boundaries)

# Define function spaces
V = VectorFunctionSpace(mesh, 'P', 2)
Q = FunctionSpace(mesh, 'P', 1)

# Boundary conditions
bc_sides = DirichletBC(V.sub(1), Constant(0.0), sides)  # u_z = 0 at x = ±50 km
bcs = [bc_sides]

# Define functions for solutions
u = Function(V, name="Displacement")
phi = Function(Q, name="PhaseField")
phi_n = Function(Q)  # Previous step phase-field
H = Function(Q, name="History")  # History variable for irreversibility

# Initialize phase-field with a central defect at (x, z) = (0, 0)
class InitialDefect(UserExpression):
    def eval(self, value, x):
        r = sqrt(x[0]**2 + x[1]**2)  # Distance from (0, 0)
        value[0] = 0.0
        if r < 1.0:  # 1 km radius disk at the bottom center
            value[0] = 0.8

    def value_shape(self):
        return ()

phi.interpolate(InitialDefect(degree=2))
phi_n.assign(phi)
H.interpolate(Constant(0.0))  # Initialize history variable to zero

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

# Body force (lunar gravity acting downward in z-direction)
g_lunar = 1.625e-6  # Lunar gravity (km/s^2)
f = Constant((0, -rho * g_lunar))

# Magmatic pressure (upward at z = 0, Gaussian in x-direction)
class MagmaticPressure(UserExpression):
    def __init__(self, pressure=1.0, **kwargs):
        super().__init__(**kwargs)
        self.pressure = pressure

    def eval(self, value, x):
        r = abs(x[0])  # Radial distance in x-direction
        sigma = radius / 1.5
        value[0] = 0  # No pressure in x-direction
        value[1] = self.pressure * np.exp(-(r**2) / (2 * sigma**2)) if near(x[1], 0.0, 0.1) else 0.0

    def value_shape(self):
        return (2,)

# Load stepping
num_steps = 40
p_start = 1e-6  # 1 Pa = 1e-6 MPa
p_end = 20.0    # Maximum pressure
p_step = (p_end - p_start) / (num_steps - 1)

# Save results incrementally
u_file = File("fracture_results_slice/displacement.pvd")
phi_file = File("fracture_results_slice/phase_field.pvd")
stress_file = File("fracture_results_slice/von_mises_stress.pvd")

for step in range(num_steps):
    p = p_start + step * p_step
    print(f"Load step {step + 1}/{num_steps}, pressure = {p} MPa")

    T_p = MagmaticPressure(pressure=p, degree=2)

    # Debug: Check total force
    total_force = assemble(dot(T_p, Constant((0, 1))) * ds(1))
    print(f"Total force on bottom boundary: {total_force} MPa·km")

    # Staggered scheme
    for stag_iter in range(5):
        # Solve displacement
        v = TestFunction(V)
        F_u = inner(g(phi) * sigma(u), grad(v)) * dx + k * inner(u, v) * ds(2) - dot(f, v) * dx - dot(T_p, v) * ds(1)
        J_u = derivative(F_u, u)
        problem_u = NonlinearVariationalProblem(F_u, u, bcs, J_u)
        solver_u = NonlinearVariationalSolver(problem_u)
        solver_u.parameters["nonlinear_solver"] = "newton"
        solver_u.parameters["newton_solver"]["linear_solver"] = "mumps"
        solver_u.parameters["newton_solver"]["relaxation_parameter"] = 0.1
        solver_u.parameters["newton_solver"]["absolute_tolerance"] = 1.0
        solver_u.parameters["newton_solver"]["relative_tolerance"] = 2e-1
        solver_u.parameters["newton_solver"]["maximum_iterations"] = 300
        solver_u.solve()

        # Update history variable (maximum elastic energy so far)
        psi = psi_e(u)
        H_new = project(conditional(gt(psi, H), psi, H), Q, solver_type="cg")
        H.assign(H_new)

        # Solve phase-field with history variable for irreversibility
        q = TestFunction(Q)
        F_phi = ((G_c / l_0 * phi + 2 * H * phi) * q + G_c * l_0 * dot(grad(phi), grad(q)) - 2 * H * q) * dx + damping * inner(phi - phi_n, q) * dx
        J_phi = derivative(F_phi, phi)
        problem_phi = NonlinearVariationalProblem(F_phi, phi, J=J_phi)
        solver_phi = NonlinearVariationalSolver(problem_phi)
        solver_phi.parameters["nonlinear_solver"] = "newton"
        solver_phi.parameters["newton_solver"]["linear_solver"] = "mumps"
        solver_phi.parameters["newton_solver"]["relaxation_parameter"] = 0.7  # Increased for better convergence
        solver_phi.parameters["newton_solver"]["absolute_tolerance"] = 1e-3  # Tighter tolerance
        solver_phi.parameters["newton_solver"]["relative_tolerance"] = 1e-3  # Tighter tolerance
        solver_phi.parameters["newton_solver"]["maximum_iterations"] = 300
        solver_phi.solve()

        # Clip phi to enforce phi >= 0 directly (avoid projection)
        phi_vec = phi.vector()
        phi_array = phi_vec.get_local()
        phi_array[phi_array < 0] = 0.0
        phi_vec.set_local(phi_array)
        phi_vec.apply("insert")

    # Update phi_n for the next step
    phi_n.assign(phi)

    # Debug: Check phi values
    phi_min = phi.vector().min()
    phi_max = phi.vector().max()
    print(f"Phi range after step {step + 1}: {phi_min} to {phi_max}")

    # Compute von Mises stress
    V_scalar = FunctionSpace(mesh, 'P', 2)
    stress = sigma(u)
    s = stress - (1/3) * tr(stress) * Identity(2)
    von_Mises = project(sqrt(3 * inner(s, s)), V_scalar, solver_type="cg")
    von_Mises.rename("VonMisesStress", "Von Mises Stress")

    # Save results every 5 steps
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
mesh_file = File("fracture_results_slice/mesh.pvd")
mesh_file << mesh
