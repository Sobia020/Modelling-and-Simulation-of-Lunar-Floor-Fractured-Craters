from dolfin import *
import numpy as np

# Parameters
length = 100000  # Domain length (100 km)
height = 20000   # Domain height (20 km)
nx, ny = 100, 20  # Mesh resolution
E = 1e9          # Young's modulus (Pa)
nu = 0.25        # Poisson's ratio
pressure = 1e5   # Upward pressure (Pa)

# Create rectangular mesh
mesh = RectangleMesh(Point(0, 0), Point(length, height), nx, ny)

# Mark boundaries
boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
boundaries.set_all(0)  # Default: no tag
bottom = AutoSubDomain(lambda x, on_boundary: on_boundary and near(x[1], 0))
bottom.mark(boundaries, 1)  # Tag bottom boundary as 1
ds = Measure("ds", domain=mesh, subdomain_data=boundaries)

# Define function space (vector for displacement)
V = VectorFunctionSpace(mesh, 'P', 2)

# Boundary conditions
def side_boundaries(x, on_boundary):
    return on_boundary and (near(x[0], 0) or near(x[0], length))

# Fix sides (Dirichlet BC: u = 0)
bc_sides = DirichletBC(V, Constant((0, 0)), side_boundaries)

# Define variational problem
u = TrialFunction(V)
v = TestFunction(V)

# Lame parameters
mu = E / (2 * (1 + nu))
lambda_ = E * nu / ((1 + nu) * (1 - 2 * nu))

# Stress tensor
def sigma(u):
    return 2 * mu * sym(grad(u)) + lambda_ * tr(sym(grad(u))) * Identity(2)

# Body force (none)
f = Constant((0, 0))

# Traction (upward pressure on bottom)
T = Constant((0, pressure))

# Variational form
a = inner(sigma(u), grad(v)) * dx
L = dot(f, v) * dx + dot(T, v) * ds(1)  # Apply traction only on bottom (tag 1)

# Solve
u = Function(V, name="Displacement")  # Explicitly name the field
solve(a == L, u, bc_sides)

# Print field name for debugging
print(f"Displacement field name: {u.name()}")

# Compute von Mises stress for fracture indication
V_scalar = FunctionSpace(mesh, 'P', 1)
stress = sigma(u)
s = stress - (1/3) * tr(stress) * Identity(2)  # Deviatoric stress
von_Mises = sqrt(3 * inner(s, s))  # Corrected for 2D plane strain

# Project von Mises stress to scalar function space
von_Mises = project(von_Mises, V_scalar, name="VonMisesStress")  # Explicitly name the stress field

# Print stress field name for debugging
print(f"Von Mises stress field name: {von_Mises.name()}")

# Save results for ParaView
u_file = File("displacement.pvd")
u_file << u
stress_file = File("von_mises_stress.pvd")
stress_file << von_Mises

# Save mesh for reference
mesh_file = File("mesh.pvd")
mesh_file << mesh
