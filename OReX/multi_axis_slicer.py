#!/usr/bin/env python3
"""
Multi-Axis Parallel Planes Slicer for OReX
Slices a mesh using parallel planes along ALL THREE axes (x, y, z) instead of just one.
Compatible with the original OReX CSL format.
"""

import argparse
import os
import numpy as np
import trimesh
from matplotlib.path import Path
from meshcut import cross_section
from shapely.geometry import LinearRing
from stl import mesh as mesh2
from tqdm import tqdm

# Import OReX Dataset classes
try:
    from Dataset.CSL import CSL, ConnectedComponent, Plane
    from Dataset.Helpers import plane_origin_from_params
    from Slicer import csl_from_mesh, plane_from_mesh, get_to_plane_cords, is_cc_hole, orient_polyline
    OREX_IMPORTS_AVAILABLE = True
except ImportError:
    print("Warning: Could not import OReX Dataset classes. Using fallback implementations.")
    OREX_IMPORTS_AVAILABLE = False

def get_verts_faces(filename):
    """Load mesh and normalize vertices."""
    scene = trimesh.load_mesh(filename)
    verts = scene.vertices
    faces = scene.faces
    
    # Center and normalize (same as original)
    verts = verts - np.mean(verts, axis=0)
    scale = 1.1 / np.max(np.absolute(verts))
    verts = verts * scale
    
    return verts, faces

def get_parallel_planes(nslices, axis='z', mesh_bounds=None):
    """Generate parallel planes along specified axis."""
    axis_normals = {
        'x': np.array([1.0, 0.0, 0.0]),
        'y': np.array([0.0, 1.0, 0.0]),
        'z': np.array([0.0, 0.0, 1.0])
    }
    
    if axis not in axis_normals:
        raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'.")
    
    base_normal = axis_normals[axis]
    plane_normals = np.tile(base_normal, (nslices, 1))
    
    if mesh_bounds is not None:
        min_d, max_d = mesh_bounds
        margin = (max_d - min_d) * 0.05
        min_d -= margin
        max_d += margin
    else:
        min_d, max_d = -1.2, 1.2
    
    ds = np.linspace(min_d, max_d, nslices)
    
    return plane_normals, ds

def calculate_mesh_bounds(verts, axis='z'):
    """Calculate mesh bounds along specified axis."""
    axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis]
    return np.min(verts[:, axis_idx]), np.max(verts[:, axis_idx])

def make_csl_from_mesh_multi_axis(filename, savepath, nslices_x, nslices_y, nslices_z):
    """Create CSL file from mesh using parallel planes along ALL THREE axes."""
    verts, faces = get_verts_faces(filename)
    modelname = os.path.split(filename)[-1].split('.')[0]
    
    # Store all planes from all axes
    all_plane_origins = []
    all_plane_normals = []
    all_ds = []
    all_ccs_per_plane = []
    all_axis_labels = []  # Track which axis each plane belongs to
    
    # Process each axis
    axes_config = [
        ('x', nslices_x),
        ('y', nslices_y), 
        ('z', nslices_z)
    ]
    
    total_planes = nslices_x + nslices_y + nslices_z
    print(f"Generating {total_planes} total planes: {nslices_x} x-axis, {nslices_y} y-axis, {nslices_z} z-axis")
    
    for axis, nslices in axes_config:
        if nslices <= 0:
            continue
            
        print(f"\nProcessing {axis}-axis with {nslices} planes...")
        
        # Calculate mesh bounds for this axis
        min_bound, max_bound = calculate_mesh_bounds(verts, axis)
        
        # Generate parallel planes for this axis
        plane_normals, ds = get_parallel_planes(nslices, axis, (min_bound, max_bound))
        
        # Normalize plane normals
        for i in range(len(plane_normals)):
            plane_normals[i] = plane_normals[i] / np.linalg.norm(plane_normals[i])
        
        # Calculate plane origins for this axis
        plane_origins = []
        for i in range(nslices):
            n = plane_normals[i]
            d = ds[i]
            if OREX_IMPORTS_AVAILABLE:
                plane_params = (*n, d)
                origin = plane_origin_from_params(plane_params)
            else:
                origin = -d * n / np.dot(n, n)
            plane_origins.append(origin)
        
        # Perform cross-sections for this axis
        ccs_per_plane = []
        print(f"Slicing mesh with {nslices} parallel planes along {axis}-axis...")
        
        for i in tqdm(range(nslices), desc=f"Slicing {axis}-axis"):
            plane_origin = plane_origins[i]
            plane_normal = plane_normals[i]
            
            try:
                cross_sections = cross_section(verts, faces, 
                                             plane_orig=plane_origin, 
                                             plane_normal=plane_normal)
                ccs_per_plane.append(cross_sections)
            except Exception as e:
                print(f"Warning: Failed to slice {axis}-axis plane {i+1}: {e}")
                ccs_per_plane.append([])
        
        valid_slices = sum(1 for ccs in ccs_per_plane if len(ccs) > 0)
        print(f"Found cross-sections in {valid_slices}/{nslices} {axis}-axis planes")
        
        # Add to combined lists
        all_plane_origins.extend(plane_origins)
        all_plane_normals.extend(plane_normals)
        all_ds.extend(ds)
        all_ccs_per_plane.extend(ccs_per_plane)
        all_axis_labels.extend([axis] * nslices)
    
    print(f"\nCompleted multi-axis slicing. Total planes processed: {len(all_plane_origins)}")
    
    # Create CSL object with planes from all axes
    csl = create_multi_axis_csl(modelname, all_plane_origins, all_plane_normals, 
                               all_ds, all_ccs_per_plane, all_axis_labels)
    
    # Save outputs
    save_sliced_mesh(csl, faces, modelname, savepath, verts)
    
    return csl

def create_multi_axis_csl(modelname, plane_origins, plane_normals, ds, ccs_per_plane, axis_labels):
    """Create a properly formatted CSL structure with planes from multiple axes."""
    
    class MultiAxisCSL:
        def __init__(self, modelname, planes):
            self.modelname = modelname
            self.planes = planes
            self.nlabels = 2  # inside and outside
        
        def to_ply(self, filename):
            """Save basic PLY file"""
            all_vertices = []
            for plane in self.planes:
                if hasattr(plane, 'vertices') and len(plane.vertices) > 0:
                    all_vertices.extend(plane.vertices)
            
            if len(all_vertices) > 0:
                vertices = np.array(all_vertices)
                with open(filename, 'w') as f:
                    f.write("ply\n")
                    f.write("format ascii 1.0\n")
                    f.write(f"element vertex {len(vertices)}\n")
                    f.write("property float x\n")
                    f.write("property float y\n")
                    f.write("property float z\n")
                    f.write("end_header\n")
                    for v in vertices:
                        f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        
        def to_file(self, filename):
            """Save properly formatted CSL file"""
            # Count only non-empty planes
            non_empty_planes = [p for p in self.planes if hasattr(p, 'vertices') and len(p.vertices) > 0]
            
            with open(filename, 'w') as f:
                f.write("CSLC\n")
                f.write(f"{len(non_empty_planes)} {self.nlabels}\n")
                
                plane_counter = 1
                for plane in non_empty_planes:
                    if hasattr(plane, 'vertices') and len(plane.vertices) > 0:
                        # Write plane header: plane_id n_vertices n_connected_components a b c d
                        f.write(f"{plane_counter} {len(plane.vertices)} {len(plane.connected_components)} ")
                        f.write(f"{plane.planeparams[0]:.7f} {plane.planeparams[1]:.7f} ")
                        f.write(f"{plane.planeparams[2]:.7f} {plane.planeparams[3]:.7f}\n")
                        
                        # Write all vertices
                        for v in plane.vertices:
                            f.write(f"{v[0]:.10f} {v[1]:.10f} {v[2]:.10f}\n")
                        
                        # Write each connected component
                        for cc in plane.connected_components:
                            f.write(f"{len(cc['vertices_indices'])} {cc['label']}")
                            for idx in cc['vertices_indices']:
                                f.write(f" {idx}")
                            f.write("\n")
                        
                        plane_counter += 1
    
    class MultiAxisPlane:
        def __init__(self, plane_id, plane_params, vertices, connected_components, axis_label):
            self.planeid = plane_id
            self.planeparams = plane_params
            self.vertices = np.array(vertices) if len(vertices) > 0 else np.empty((0, 3))
            self.connected_components = connected_components
            self.axis_label = axis_label  # Track which axis this plane belongs to
            
        def is_empty(self):
            return len(self.vertices) == 0
    
    planes = []
    plane_id_counter = 1
    
    for i, (origin, normal, d, ccs, axis_label) in enumerate(zip(plane_origins, plane_normals, ds, ccs_per_plane, axis_labels)):
        plane_params = (*normal, d)
        
        # Process each cross-section as a separate connected component
        all_vertices = []
        connected_components = []
        
        for cc_idx, cc in enumerate(ccs):
            if len(cc) >= 3:  # Valid cross-section (at least 3 points for a polygon)
                # Add vertices from this cross-section
                cc_start_idx = len(all_vertices)
                all_vertices.extend(cc)
                cc_end_idx = len(all_vertices)
                
                # Create connected component with proper indices
                cc_indices = list(range(cc_start_idx, cc_end_idx))
                connected_components.append({
                    'vertices_indices': cc_indices,
                    'label': 1,  # inside label
                    'is_hole': False
                })
        
        # Only create plane if it has valid connected components
        if connected_components:
            plane = MultiAxisPlane(plane_id_counter, plane_params, all_vertices, connected_components, axis_label)
            planes.append(plane)
            plane_id_counter += 1
    
    return MultiAxisCSL(modelname, planes)

def save_sliced_mesh(csl, faces, modelname, savepath, verts):
    """Save the sliced mesh files."""
    os.makedirs(savepath, exist_ok=True)
    
    # Save original mesh as STL
    if len(faces) > 0:
        my_mesh = mesh2.Mesh(np.zeros(len(faces), dtype=mesh2.Mesh.dtype))
        for i, f in enumerate(faces):
            for j in range(3):
                my_mesh.vectors[i][j] = verts[f[j]]
        my_mesh.save(os.path.join(savepath, f"{modelname}.stl"))
        print(f"Saved original mesh: {savepath}/{modelname}.stl")
    
    # Save CSL files
    try:
        ply_path = os.path.join(savepath, f"{modelname}_multiaxis.ply")
        csl_path = os.path.join(savepath, f"{modelname}_multiaxis.csl")
        
        csl.to_ply(ply_path)
        csl.to_file(csl_path)
        
        print(f"Saved multi-axis CSL files:")
        print(f"  PLY: {ply_path}")
        print(f"  CSL: {csl_path}")
        
        # Verify CSL file was created correctly
        if os.path.exists(csl_path):
            with open(csl_path, 'r') as f:
                lines = f.readlines()
                print(f"  CSL file created with {len(lines)} lines")
                if len(lines) > 2:
                    print(f"  Header: {lines[1].strip()}")
        
    except Exception as e:
        print(f"Warning: Failed to save CSL files: {e}")

def visualize_slicing_info(csl, nslices_x, nslices_y, nslices_z):
    """Print information about the slicing results."""
    try:
        valid_planes = [p for p in csl.planes if not p.is_empty()]
    except:
        valid_planes = csl.planes
    
    # Count planes by axis
    axis_counts = {'x': 0, 'y': 0, 'z': 0}
    if hasattr(valid_planes[0], 'axis_label'):
        for plane in valid_planes:
            if hasattr(plane, 'axis_label'):
                axis_counts[plane.axis_label] += 1
    
    print(f"\nMulti-Axis Slicing Results:")
    print(f"  Model: {csl.modelname}")
    print(f"  Total planes requested: {nslices_x + nslices_y + nslices_z}")
    print(f"    X-axis: {nslices_x} requested → {axis_counts['x']} non-empty")
    print(f"    Y-axis: {nslices_y} requested → {axis_counts['y']} non-empty") 
    print(f"    Z-axis: {nslices_z} requested → {axis_counts['z']} non-empty")
    print(f"  Total non-empty slices: {len(valid_planes)}")
    
    if valid_planes:
        try:
            total_vertices = sum(len(p.vertices) for p in valid_planes)
            total_components = sum(len(p.connected_components) for p in valid_planes)
            print(f"  Total vertices in slices: {total_vertices}")
            print(f"  Total connected components: {total_components}")
        except:
            print(f"  Additional information not available")

def main():
    parser = argparse.ArgumentParser(description='Slice a mesh using parallel planes across all three axes')
    parser.add_argument('input', type=str, help='Path to input mesh file')
    parser.add_argument('outdir', type=str, help='Output directory to save results')
    
    # Option 1: Single slice count for all axes
    parser.add_argument('nslices', type=int, nargs='?', help='Number of parallel slices per axis (applied to all axes)')
    
    # Option 2: Separate slice counts for each axis
    parser.add_argument('--nslices-x', type=int, help='Number of slices along x-axis')
    parser.add_argument('--nslices-y', type=int, help='Number of slices along y-axis') 
    parser.add_argument('--nslices-z', type=int, help='Number of slices along z-axis')
    
    parser.add_argument('--visualize', action='store_true',
                       help='Display slicing information')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' does not exist.")
        return 1
    
    # Determine slice counts for each axis
    if args.nslices_x is not None or args.nslices_y is not None or args.nslices_z is not None:
        # Use individual axis specifications
        nslices_x = args.nslices_x or 0
        nslices_y = args.nslices_y or 0
        nslices_z = args.nslices_z or 0
    elif args.nslices is not None:
        # Use same count for all axes
        if args.nslices <= 0:
            print("Error: Number of slices must be positive.")
            return 1
        nslices_x = nslices_y = nslices_z = args.nslices
    else:
        print("Error: Must specify either 'nslices' or individual --nslices-x/y/z arguments.")
        return 1
    
    if nslices_x + nslices_y + nslices_z == 0:
        print("Error: At least one axis must have slices > 0.")
        return 1
    
    try:
        print(f"Multi-axis slicing '{args.input}':")
        print(f"  X-axis: {nslices_x} slices")
        print(f"  Y-axis: {nslices_y} slices") 
        print(f"  Z-axis: {nslices_z} slices")
        print(f"  Total: {nslices_x + nslices_y + nslices_z} slices")
        
        # Perform multi-axis slicing
        csl = make_csl_from_mesh_multi_axis(args.input, args.outdir, nslices_x, nslices_y, nslices_z)
        
        # Show results
        if args.visualize:
            visualize_slicing_info(csl, nslices_x, nslices_y, nslices_z)
        
        # Count non-empty slices
        try:
            non_empty_slices = len([p for p in csl.planes if not p.is_empty()])
        except:
            non_empty_slices = len(csl.planes) if hasattr(csl, 'planes') else 0
        
        modelname = os.path.split(args.input)[-1].split('.')[0]
        print(f"\n✓ Success! Generated multi-axis CSL '{csl.modelname}' with {non_empty_slices} non-empty slices")
        print(f"✓ All artifacts saved to: {args.outdir}")
        print(f"\nYou can now run OReX with:")
        print(f"python Main.py ./Artifacts {args.outdir}/{modelname}_multiaxis.csl --cuda_device 0")
        
    except Exception as e:
        print(f"Error during slicing: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
