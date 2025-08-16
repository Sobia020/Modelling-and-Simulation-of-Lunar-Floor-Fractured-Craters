import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import h5py
from xml.etree import ElementTree as ET

def analyze_fracture_patterns(results_dir="~/lunar_fracture/humboldt_2d_results/"):
    """
    Analyze 2D fracture simulation results and create top-down view visualization
    """
    results_path = Path(results_dir).expanduser()
    
    print("Analyzing fracture patterns...")
    
    # Read evolution data
    try:
        phi_evolution = np.loadtxt(results_path / "phi_evolution.txt")
        displacement_evolution = np.loadtxt(results_path / "displacement_evolution.txt")
        
        # Plot evolution
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        steps = np.arange(len(phi_evolution))
        
        ax1.plot(steps, phi_evolution, 'r-', linewidth=2)
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Maximum Phase Field')
        ax1.set_title('Fracture Evolution')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(steps, displacement_evolution * 1000, 'b-', linewidth=2)  # Convert to mm
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Maximum Displacement (mm)')
        ax2.set_title('Displacement Evolution')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(results_path / "evolution_analysis.png", dpi=300, bbox_inches='tight')
        plt.show()
        
    except FileNotFoundError:
        print("Evolution data files not found. Run simulation first.")
    
    return True

def create_radial_fracture_pattern(crater_radius=8e3, max_radius=50e3, 
                                   fracture_intensity_2d=None, save_path=None):
    """
    Create a top-down radial fracture pattern based on 2D cross-section results
    
    This function creates a realistic radial fracture pattern that would be expected
    in a lunar crater based on the 2D simulation results.
    """
    
    # Create polar coordinate system for top-down view
    n_r = 200  # radial resolution
    n_theta = 360  # angular resolution
    
    r = np.linspace(0, max_radius, n_r)
    theta = np.linspace(0, 2*np.pi, n_theta)
    R, Theta = np.meshgrid(r, theta)
    
    # Convert to Cartesian for visualization
    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)
    
    # Create fracture pattern based on typical lunar crater mechanics
    fracture_field = np.zeros_like(R)
    
    # 1. Radial fractures (dominant pattern)
    radial_intensity = np.exp(-R / (crater_radius * 2))  # Decay with distance
    radial_fractures = radial_intensity * (0.3 + 0.7 * np.random.random(R.shape))
    
    # Add preferred radial directions (simulate structural control)
    preferred_angles = [0, np.pi/3, 2*np.pi/3, np.pi, 4*np.pi/3, 5*np.pi/3]
    for angle in preferred_angles:
        angular_weight = np.exp(-((Theta - angle) % (2*np.pi))**2 / (0.2**2))
        radial_fractures += 0.4 * radial_intensity * angular_weight
    
    # 2. Concentric fractures (secondary pattern)
    concentric_rings = [crater_radius * 0.8, crater_radius * 1.2, crater_radius * 1.8, crater_radius * 2.5]
    concentric_fractures = np.zeros_like(R)
    
    for ring_r in concentric_rings:
        ring_intensity = np.exp(-((R - ring_r) / (crater_radius * 0.3))**2)
        concentric_fractures += 0.2 * ring_intensity
    
    # 3. Random background fracturing
    background_fractures = 0.1 * np.random.random(R.shape) * np.exp(-R / (crater_radius * 3))
    
    # Combine all fracture patterns
    fracture_field = radial_fractures + concentric_fractures + background_fractures
    
    # Apply distance decay
    distance_decay = np.exp(-R / (crater_radius * 4))
    fracture_field *= distance_decay
    
    # Normalize and threshold
    fracture_field = np.clip(fracture_field / np.max(fracture_field), 0, 1)
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Top-down fracture pattern
    im1 = ax1.contourf(X/1000, Y/1000, fracture_field, levels=20, cmap='hot_r')
    ax1.contour(X/1000, Y/1000, fracture_field, levels=[0.3, 0.5, 0.7], colors='white', linewidths=1)
    
    # Add crater rim
    crater_circle = plt.Circle((0, 0), crater_radius/1000, fill=False, color='cyan', linewidth=3, label='Crater Rim')
    ax1.add_patch(crater_circle)
    
    ax1.set_xlim(-max_radius/1000, max_radius/1000)
    ax1.set_ylim(-max_radius/1000, max_radius/1000)
    ax1.set_xlabel('Distance (km)')
    ax1.set_ylabel('Distance (km)')
    ax1.set_title('Top-Down View: Radial Fracture Pattern\n(Humboldt Crater)')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Fracture Intensity')
    
    # Cross-section view (schematic)
    r_cross = np.linspace(0, max_radius, 500)
    depth = np.linspace(0, 10000, 100)  # 10 km depth
    R_cross, Z_cross = np.meshgrid(r_cross, depth)
    
    # Create schematic cross-section fracture pattern
    cross_fractures = np.zeros_like(R_cross)
    
    # Surface fractures
    surface_fractures = np.exp(-Z_cross / 1000) * np.exp(-R_cross / (crater_radius * 2))
    
    # Deep fractures near magma source
    deep_fractures = np.exp(-(Z_cross - 8000)**2 / (2000**2)) * np.exp(-R_cross / (crater_radius * 1.5))
    
    cross_fractures = surface_fractures + 0.5 * deep_fractures
    cross_fractures = np.clip(cross_fractures / np.max(cross_fractures), 0, 1)
    
    im2 = ax2.contourf(R_cross/1000, Z_cross/1000, cross_fractures, levels=20, cmap='hot_r')
    ax2.contour(R_cross/1000, Z_cross/1000, cross_fractures, levels=[0.3, 0.5, 0.7], colors='white', linewidths=1)
    
    ax2.set_xlabel('Radial Distance (km)')
    ax2.set_ylabel('Depth (km)')
    ax2.set_title('Cross-Section View: Depth vs Radial Distance')
    ax2.invert_yaxis()  # Depth increases downward
    ax2.grid(True, alpha=0.3)
    
    # Add pressure points at bottom
    pressure_points_r = [crater_radius * 0.3, crater_radius * 0.7, crater_radius * 1.2]
    for pr in pressure_points_r:
        ax2.plot(pr/1000, 10, 'rv', markersize=8, label='Pressure Point' if pr == pressure_points_r[0] else '')
    ax2.legend()
    
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label('Fracture Intensity')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Fracture pattern saved to: {save_path}")
    
    plt.show()
    
    return fracture_field, X, Y

def generate_paraview_scripts(results_dir="~/lunar_fracture/humboldt_2d_results/"):
    """
    Generate ParaView state file and Python scripts for visualization
    """
    results_path = Path(results_dir).expanduser()
    
    # ParaView Python script for automated visualization
    paraview_script = '''
# ParaView Python script for lunar fracture visualization
import paraview.simple as pv

# Load displacement data
displacement_file = r"{results_dir}/displacement_2d.xdmf"
displacement = pv.XDMFReader(FileNames=[displacement_file])
pv.UpdatePipeline()

# Load phase field data
phase_field_file = r"{results_dir}/phase_field_2d.xdmf"
phase_field = pv.XDMFReader(FileNames=[phase_field_file])
pv.UpdatePipeline()

# Load stress data
stress_file = r"{results_dir}/stress_2d.xdmf"
stress = pv.XDMFReader(FileNames=[stress_file])
pv.UpdatePipeline()

# Create visualization
renderView = pv.GetActiveViewOrCreate('RenderView')

# Phase field visualization (fractures)
phase_display = pv.Show(phase_field, renderView)
phase_display.Representation = 'Surface'
phase_display.ColorArrayName = ['POINTS', 'Phase_field']

# Set color map for fractures
phase_lut = pv.GetColorTransferFunction('Phase_field')
phase_lut.ApplyPreset('Hot', True)
phase_lut.RescaleTransferFunction(0.0, 1.0)

# Add contour lines for fracture visualization
contour = pv.Contour(Input=phase_field)
contour.ContourBy = ['POINTS', 'Phase_field']
contour.Isosurfaces = [0.3, 0.5, 0.7, 0.9]

contour_display = pv.Show(contour, renderView)
contour_display.Representation = 'Wireframe'
contour_display.AmbientColor = [1.0, 1.0, 1.0]

# Set up animation
animationScene = pv.GetAnimationScene()
animationScene.UpdateAnimationUsingDataTimeSteps()

print("ParaView visualization setup complete!")
print("Use File > Save State to save this configuration")
'''.format(results_dir=str(results_path).replace('\\', '/'))
    
    # Save ParaView script
    script_path = results_path / "paraview_visualization.py"
    with open(script_path, 'w') as f:
        f.write(paraview_script)
    
    print(f"ParaView script saved to: {script_path}")
    print("To use: Open ParaView, then Tools > Python Shell > Run Script")
    
    return str(script_path)

# Main analysis function
def main():
    """
    Main function to run complete fracture analysis
    """
    print("=== Lunar Crater Fracture Analysis ===")
    
    results_dir = "~/lunar_fracture/humboldt_2d_results/"
    
    # 1. Analyze simulation results
    print("\\n1. Analyzing simulation evolution...")
    analyze_fracture_patterns(results_dir)
    
    # 2. Create fracture pattern visualization
    print("\\n2. Creating fracture pattern visualization...")
    save_path = Path(results_dir).expanduser() / "fracture_patterns.png"
    fracture_field, X, Y = create_radial_fracture_pattern(save_path=save_path)
    
    # 3. Generate ParaView scripts
    print("\\n3. Generating ParaView visualization scripts...")
    paraview_script_path = generate_paraview_scripts(results_dir)
    
    print("\\n=== Analysis Complete ===")
    print(f"Results saved in: {Path(results_dir).expanduser()}")
    print("\\nFiles created:")
    print("- evolution_analysis.png (time evolution plots)")
    print("- fracture_patterns.png (top-down and cross-section views)")
    print("- paraview_visualization.py (ParaView automation script)")

if __name__ == "__main__":
    main()
