import pyvista as pv
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

def load_and_prepare_mesh(obj_file_path):
    """Load OBJ file and extract the largest component."""
    mesh = pv.read(obj_file_path)
    bodies = mesh.split_bodies()

    print(f"\n{obj_file_path}:")
    print(f"Found {len(bodies)} connected components")

    largest_body = max(bodies, key=lambda x: x.n_points)
    print(f"Largest component: {largest_body.n_points} points, {largest_body.n_cells} cells")

    return largest_body


def normalize_meshes(mesh1, mesh2):
    """Normalize two meshes to the same bounding box scale."""

    mesh1.points = normalize_points(p=mesh1.points)
    mesh2.points = normalize_points(p=mesh2.points)

    bounds1, bounds2 = mesh1.bounds, mesh2.bounds
    
    common_bounds = [
        min(bounds1[0], bounds2[0]), max(bounds1[1], bounds2[1]),
        min(bounds1[2], bounds2[2]), max(bounds1[3], bounds2[3]),
        min(bounds1[4], bounds2[4]), max(bounds1[5], bounds2[5]),
    ]
    
    print(f"\nCommon bounds: {common_bounds}")

    return mesh1.clip_box(bounds=common_bounds, invert = False), mesh2.clip_box(bounds=common_bounds, invert = False)

def normalize_points(p = np.array([0]), minmax = True):
    
    if minmax:
        if p.ndim == 1:
            return (p - np.min(p))/(np.max(p) - np.min(p))
        else:
            return (p - np.min(p, axis = 0))/(np.max(p, axis = 0) - np.min(p, axis = 0))
    else:
        if p.ndim == 1:
            return p/np.max(p)
        else:
            return p/np.max(p, axis = 0)      
        


def compute_distances(mesh1, mesh2):
    """Compute bidirectional point-to-surface distances."""
    # Mesh1 to Mesh2
    _, closest_points1 = mesh2.find_closest_cell(mesh1.points, return_closest_point=True)
    distances1 = np.linalg.norm(mesh1.points - closest_points1, axis=1)

    # Mesh2 to Mesh1
    _, closest_points2 = mesh1.find_closest_cell(mesh2.points, return_closest_point=True)
    distances2 = np.linalg.norm(mesh2.points - closest_points2, axis=1)

    return distances1, distances2


def compute_metrics(distances1, distances2):
    """Compute all distance metrics."""
    metrics = {
        'hausdorff': max(np.max(distances1), np.max(distances2)),
        'chamfer': (np.mean(distances1) + np.mean(distances2)) / 2,
        'mean_d1': np.mean(distances1),
        'mean_d2': np.mean(distances2),
        'max_d1': np.max(distances1),
        'max_d2': np.max(distances2),
        'std_d1': np.std(distances1),
        'std_d2': np.std(distances2)
    }

    print(f"\n{'='*60}")
    print("DISTANCE METRICS")
    print(f"{'='*60}")
    print(f"Hausdorff Distance:        {metrics['hausdorff']:.6f}")
    print(f"Chamfer Distance:          {metrics['chamfer']:.6f}")
    print(f"\nOriginal → Reconstructed:")
    print(f"  Mean: {metrics['mean_d1']:.6f}, Max: {metrics['max_d1']:.6f}, Std: {metrics['std_d1']:.6f}")
    print(f"\nReconstructed → Original:")
    print(f"  Mean: {metrics['mean_d2']:.6f}, Max: {metrics['max_d2']:.6f}, Std: {metrics['std_d2']:.6f}")

    return metrics


def compute_surface_coverage(mesh1, mesh2, threshold=0.01):
    """Compute surface coverage - percentage of surface within threshold distance."""
    _, closest_points = mesh2.find_closest_cell(mesh1.points, return_closest_point=True)
    distances = np.linalg.norm(mesh1.points - closest_points, axis=1)

    coverage = np.sum(distances <= threshold) / len(distances) * 100
    print(f"\nSurface Coverage (threshold={threshold}): {coverage:.2f}%")

    return distances, coverage


def compute_error_prone_regions(distances, percentile=90):
    """
    Identify error-prone regions using percentile-based thresholding.

    Concept: Statistical outlier detection
    - Uses percentile to identify regions with abnormally high errors
    - Default 90th percentile = top 10% worst errors
    - Creates binary classification: high error vs acceptable error

    Args:
        distances: Array of point-to-surface distances
        percentile: Percentile threshold (default: 90 = top 10% errors)

    Returns:
        threshold: The distance value at the specified percentile
        percentage: Percentage of points exceeding threshold
    """
    threshold = np.percentile(distances, percentile)
    high_error_count = np.sum(distances > threshold)
    percentage = (high_error_count / len(distances)) * 100

    print(f"\nError-Prone Regions (≥{percentile}th percentile):")
    print(f"  Threshold: {threshold:.6f}")
    print(f"  Affected points: {high_error_count} ({percentage:.2f}%)")

    return threshold, percentage





def plot_error_prone_regions(mesh2_norm, error_threshold, error_percentage, error_percentile, window_size=(1000, 800), file_name = 'test'):

    """7. Error-Prone Regions - Interactive Window"""
    store_direc = 'fig_9' 

    if not os.path.isdir(store_direc):
        os.makedirs(store_direc)

    # print(mesh2_norm['file_name'][0])
            
    # p = pv.Plotter()
    p = pv.Plotter(window_size = [3840, 2160], off_screen=True)

    # Show base mesh in light gray
    p.add_mesh(mesh2_norm, color='lightgray', opacity=0.2,
                     show_edges=False, edge_color='gray', line_width=0.3)

    # Extract and highlight error-prone regions
    error_prone = mesh2_norm.threshold(error_threshold, scalars='distance')
    if error_prone.n_points > 0:
        p.add_mesh(error_prone, scalars='distance', cmap='Reds',
                         show_scalar_bar=False, opacity=0.95,
                         show_edges=False, line_width=0.5 )
    

    p.camera.roll += 90
    p.camera.azimuth -= 90
    p.camera.elevation +=15
    p.add_light(pv.Light(intensity = 0.3))

    # plotter.add_axes()
    # plotter.set_background('white')
    # p.show()
    # p.show(auto_close=True, screenshot=os.path.join(store_direc, file_name + "_error_rv_endo_reds_recon_mesh.png"))

    return error_prone.n_cells/mesh2_norm.n_cells


def plot_tiered_error_analysis(mesh2_tiered, dist2, mesh_opacity=0.85, window_size=(1000, 800)):
    """8. Tiered Error Analysis - Interactive Window"""
    plotter = pv.Plotter(window_size=window_size)
    
    # Compute percentiles for display
    p50 = np.percentile(dist2, 50)
    p75 = np.percentile(dist2, 75)
    p90 = np.percentile(dist2, 90)
    
    plotter.add_mesh(mesh2_tiered, scalars='error_level', cmap='YlOrRd',
                     show_scalar_bar=True, opacity=mesh_opacity,
                     show_edges=False,
                     scalar_bar_args={'title': 'Error Level\n0=Low, 3=Critical', 'color': 'black', 'title_font_size': 18, 'label_font_size': 16})
    plotter.add_text(f"8. Tiered Error Analysis (Multi-Level Classification)\n"
                     f"Level 0 (Low): < 50th percentile ({p50:.6f})\n"
                     f"Level 1 (Moderate): 50th-75th percentile ({p50:.6f} - {p75:.6f})\n"
                     f"Level 2 (High): 75th-90th percentile ({p75:.6f} - {p90:.6f})\n"
                     f"Level 3 (Critical): ≥ 90th percentile ({p90:.6f})", 
                     font_size=12, color='black', position='upper_left')
    plotter.add_axes()
    plotter.set_background('white')
    plotter.show(title="8. Tiered Error Analysis")


def comprehensive_visualization_separate_windows(file1, file2, coverage_threshold=0.01, 
                                                  mesh_opacity=0.85, error_percentile=90,
                                                  window_size=(1000, 800), extract_value = 1):
    """
    Comprehensive visualization with separate interactive windows for each metric.
    
    Args:
        file1: Path to original mesh OBJ file
        file2: Path to reconstructed mesh OBJ file
        coverage_threshold: Threshold for surface coverage analysis (default: 0.01)
        mesh_opacity: Opacity for heatmap meshes (0.0-1.0, default: 0.85)
        error_percentile: Percentile for error-prone region detection (default: 90)
        window_size: Size of each window (default: (1000, 800))
    
    Creates 8 separate interactive windows:
    1. Overlay comparison
    2. Distance heatmap (Original → Reconstructed)
    3. Distance heatmap (Reconstructed → Original)
    4. Hausdorff distance visualization
    5. Chamfer distance visualization
    6. Surface coverage visualization
    7. Error-prone regions (High Error Hotspots)
    8. Tiered error analysis
    """
    # Load and normalize meshes
    print("Loading meshes...")
    mesh1 = load_and_prepare_mesh(file1)
    mesh2 = load_and_prepare_mesh(file2)

    print("\nNormalizing meshes...")
    mesh1_norm, mesh2_norm = normalize_meshes(mesh1, mesh2)

    mesh2_norm['file_name'] = np.repeat(np.array(os.path.basename(file1)), mesh2_norm.points.shape[0])

    surf1 = mesh1_norm.extract_surface().compute_normals(cell_normals=True, point_normals=False, inplace=True)
    surf2 = mesh2_norm.extract_surface().compute_normals(cell_normals=True, point_normals=False, inplace=True)

    y_axis_vector = np.array([0.0, 1.0, 0.0])

    surf1_dot = np.dot(surf1["Normals"], y_axis_vector)
    surf2_dot = np.dot(surf2["Normals"], y_axis_vector)

    # uncapped_surf1_ids = np.arange(surf1.n_cells)[((surf1_dot <= np.cos(np.radians(15))))]
    # uncapped_surf1 = surf1.extract_cells(uncapped_surf1_ids)    
    uncapped_surf1 = surf1.clip("y", origin = [0,0.92,0], invert = True)
    uncapped_surf1_connect = uncapped_surf1.connectivity()
    endo1= uncapped_surf1_connect.extract_values(extract_value).extract_surface()
    endo1_curvature = endo1.curvature(curv_type = 'mean')
    endo1['curv'] = endo1_curvature
    # endo1 = endo1.clip("y", origin = [0,0.92,0], invert = True)
    endo1 = endo1.point_data_to_cell_data()
    print(endo1.array_names)
    
    # endo.plot(scalars = 'ori', cmap = 'jet')
    
    # uncapped_surf2_ids = np.arange(surf2.n_cells)[((surf2_dot <= np.cos(np.radians(15))))]
    # uncapped_surf2 = surf2.extract_cells(uncapped_surf2_ids)
    uncapped_surf2 = surf2.clip("y", origin = [0,0.92,0], invert = True)
    uncapped_surf2_connect = uncapped_surf2.connectivity()
    endo2 = uncapped_surf2_connect.extract_values(extract_value).extract_surface()
    endo2_curvature = endo2.curvature(curv_type = 'mean')
    endo2['curv'] = endo2_curvature
    # endo2 = endo2.clip("y", origin = [0,0.92,0], invert = True)
    endo2 = endo2.point_data_to_cell_data()


    # Compute distances
    print("\nComputing distances...")
    dist1, dist2 = compute_distances(endo1,endo2)

    # Compute metrics
    metrics = compute_metrics(dist1, dist2)

    # Compute surface coverage
    coverage_dist, coverage = compute_surface_coverage(endo1,endo2, coverage_threshold)

    # Compute error-prone regions
    error_threshold, error_percentage = compute_error_prone_regions(dist2, error_percentile)

    # Add distances to meshes
    endo1['distance'] = dist1
    endo2['distance'] = dist2
    endo1['coverage'] = coverage_dist

    # Compute max distance for consistent color scaling
    max_dist = max(np.max(dist1), np.max(dist2))

    # Prepare data for visualizations
    endo1_coverage = endo1.copy()
    endo1_coverage['within_threshold'] = coverage_dist <= coverage_threshold

    endo2_tiered = endo2.copy()
    p50 = np.percentile(dist2, 50)
    p75 = np.percentile(dist2, 75)
    p90 = np.percentile(dist2, 90)
    error_level = np.zeros(len(dist2))
    error_level[dist2 >= p50] = 1  # Moderate
    error_level[dist2 >= p75] = 2  # High
    error_level[dist2 >= p90] = 3  # Critical
    endo2_tiered['error_level'] = error_level

    print("\n" + "="*60)
    print("OPENING INTERACTIVE WINDOWS")
    print("="*60)
    print("Close each window to proceed to the next visualization.")
    print("Use mouse to rotate, zoom, and pan each view.")
    print("="*60 + "\n")



    

    # Create all visualizations in separate windows
    # plot_overlay_comparison(mesh1_norm, mesh2_norm, window_size)
    # plot_distance_heatmap_original_to_recon(mesh1_norm, metrics, max_dist, mesh_opacity, window_size)
    # plot_distance_heatmap_recon_to_original(mesh2_norm, metrics, max_dist, mesh_opacity, window_size)
    # plot_hausdorff_visualization(mesh2_norm, metrics, window_size)
    # plot_chamfer_distance(mesh2_norm, metrics, max_dist, mesh_opacity, window_size)
    # plot_surface_coverage(mesh1_coverage, coverage, coverage_threshold, mesh_opacity, window_size)
    error_prove_coverage = plot_error_prone_regions(endo2, error_threshold, error_percentage, error_percentile, window_size, file_name=mesh2_norm['file_name'][0])
    # plot_tiered_error_analysis(mesh2_tiered, dist2, mesh_opacity, window_size)

    print("\n" + "="*60)
    print("All visualizations completed!")
    print("="*60)

    return error_prove_coverage, metrics


# Usage
if __name__ == "__main__":

    direc = os.getcwd()

    recon_direc = os.path.join(direc, "Data\\FE_dataset\\")
    og_direc = os.path.join(direc, "Phantoms\\FE_dataset\\")

    recon_files = []

    for r, _, f in os.walk(recon_direc):
        for file in f:
            fid = os.path.join(r,file)
            if 'checkpoints' in fid and 'mesh_5' in fid and file.endswith('.obj'):
                recon_files.append(fid)

    og_files = []
  

    for r, _, f in os.walk(og_direc):
        for file in f:
            fid = os.path.join(r,file)
            if file.endswith('.obj'):
                og_files.append(fid)

    og_recon_files_pair = []

    for s1 in og_files:
        matches = [i for i,p in enumerate(recon_files) if os.path.basename(s1).split('.')[0] in p]
        if len(matches) != 0:
            og_recon_files_pair.append((s1, recon_files[matches[0]]))
    
    print(len(og_recon_files_pair))


    coverage_l = []

    extract_value_l = [1,2]

    for val in extract_value_l:

        l = []
        for i in range(len(og_recon_files_pair)):
            original_file = og_recon_files_pair[i][0]
            reconstructed_file = og_recon_files_pair[i][1]


            # Run comprehensive visualization with separate interactive windows
            error, metrics = comprehensive_visualization_separate_windows(
                original_file, 
                reconstructed_file,
                coverage_threshold=0.01,    # Adjust based on your scale
                mesh_opacity=0.85,          # Transparency (0.7-0.9 recommended)
                error_percentile=90,        # Top 10% errors highlighted (90th percentile)
                window_size=(1000, 800), extract_value= val    # Width x Height of each window
            )
            
            l.append(error*100)
        coverage_l.append(l)

    

    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["axes.labelweight"] = "bold" 
    plt.rcParams["font.size"] = 20 # Create figure fig, ax = plt.subplots(figsize=(8,6))    

    fig, ax = plt.subplots(figsize=(6,6))

    labels = ['LV Endo', 'RV Endo']

    colors = ["red", "cyan"] 
    linestyle = '--'
    linewidth = 3

    for reg, label, color in zip(coverage_l, labels, colors):
        x = np.linspace(0, 1, len(reg))

        y_smooth = gaussian_filter1d(reg, sigma=0.2)

        # Plot
        ax.plot(x, y_smooth, label=label,
                linewidth=linewidth,
                linestyle=linestyle,
                color=color,
                )
    
    ax.set_ylim(10, 20)
    ax.set_xlabel("Normalized time")
    ax.set_ylabel("Relative area in the 90$^{\mathrm{th}}$ percentile region (%)")
    ax.legend()

    plt.tight_layout()
    
    plt.savefig("smoothed_coverage_plot.png", dpi=300, bbox_inches="tight")
    plt.close()

