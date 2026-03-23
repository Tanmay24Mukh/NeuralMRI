"""
Parallel Planes Slicer for OReX - CORRECTED CSL FORMAT
Slices a mesh using parallel planes along a specified axis instead of random planes.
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
from scipy.spatial.transform import Rotation as R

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
    
    rotation_angles = (45, 0, 0)
    if rotation_angles is not None:
        rotation = R.from_euler('xyz', rotation_angles, degrees=True)
        verts = rotation.apply(verts)

    rotation_angles = (0, 0, 135)
    if rotation_angles is not None:
        rotation = R.from_euler('xyz', rotation_angles, degrees=True)
        verts = rotation.apply(verts)    

        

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


def make_csl_from_mesh_parallel(filename, savepath, nslices, axis='z'):
    """Create CSL file from mesh using parallel planes."""
    verts, faces = get_verts_faces(filename)
    modelname = os.path.split(filename)[-1].split('.')[0]
    
    # Calculate mesh bounds along the specified axis
    min_bound, max_bound = calculate_mesh_bounds(verts, axis)
    
    # Generate parallel planes
    plane_normals, ds = get_parallel_planes(nslices, axis, (min_bound, max_bound))
    
    print(f"Generated {len(plane_normals)} plane normals")
    
    # Normalize plane normals
    for i in range(len(plane_normals)):
        plane_normals[i] = plane_normals[i] / np.linalg.norm(plane_normals[i])
    
    # Calculate plane origins
    plane_origins = []
    for i in range(nslices):
        n = plane_normals[i]
        d = ds[i]
        if OREX_IMPORTS_AVAILABLE:
            plane_params = (*n, d)
            origin = plane_origin_from_params(plane_params)
        else:
            # FIXED: Corrected sign - for a plane at distance d from origin along normal n,
            # a point on the plane is d * n (not -d * n)
            origin = d * n
        plane_origins.append(origin)
    
    # Perform cross-sections
    print(f"Slicing mesh with {nslices} parallel planes along {axis}-axis...")
    ccs_per_plane = []
    
    for i in range(nslices):
        plane_origin = plane_origins[i]
        plane_normal = plane_normals[i]
        
        try:
            cross_sections = cross_section(verts, faces, 
                                         plane_orig=plane_origin, 
                                         plane_normal=plane_normal)
            ccs_per_plane.append(cross_sections)
        except Exception as e:
            print(f"Warning: Failed to slice plane {i+1}: {e}")
            ccs_per_plane.append([])
    
    print(f"Completed slicing. Found cross-sections in {sum(1 for ccs in ccs_per_plane if len(ccs) > 0)} planes")
    
    # Create CSL object with proper format
    csl = create_proper_csl(modelname, plane_origins, plane_normals, ds, ccs_per_plane)
    
    # Save outputs
    save_sliced_mesh(csl, faces, modelname, savepath, verts)
    
    return csl


def create_proper_csl(modelname, plane_origins, plane_normals, ds, ccs_per_plane):
    """Create a properly formatted CSL structure."""
    
    class ProperCSL:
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
    
    class ProperPlane:
        def __init__(self, plane_id, plane_params, vertices, connected_components):
            self.planeid = plane_id
            self.planeparams = plane_params
            self.vertices = np.array(vertices) if len(vertices) > 0 else np.empty((0, 3))
            self.connected_components = connected_components
            
        def is_empty(self):
            return len(self.vertices) == 0
    
    planes = []
    for i, (origin, normal, d, ccs) in enumerate(zip(plane_origins, plane_normals, ds, ccs_per_plane)):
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
            plane = ProperPlane(i + 1, plane_params, all_vertices, connected_components)
            planes.append(plane)
    
    return ProperCSL(modelname, planes)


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
        ply_path = os.path.join(savepath, f"{modelname}.ply")
        csl_path = os.path.join(savepath, f"{modelname}.csl")
        
        csl.to_ply(ply_path)
        csl.to_file(csl_path)
        
        print(f"Saved CSL files:")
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


def visualize_slicing_info(csl, axis, nslices):
    """Print information about the slicing results."""
    try:
        valid_planes = [p for p in csl.planes if not p.is_empty()]
    except:
        valid_planes = csl.planes
    
    print(f"\nSlicing Results:")
    print(f"  Model: {csl.modelname}")
    print(f"  Slicing axis: {axis}")
    print(f"  Total planes requested: {nslices}")
    print(f"  Non-empty slices: {len(valid_planes)}")
    
    if valid_planes:
        try:
            total_vertices = sum(len(p.vertices) for p in valid_planes)
            total_components = sum(len(p.connected_components) for p in valid_planes)
            print(f"  Total vertices in slices: {total_vertices}")
            print(f"  Total connected components: {total_components}")
        except:
            print(f"  Additional information not available")


def main():
    parser = argparse.ArgumentParser(description='Slice a mesh using parallel planes')
    parser.add_argument('input', type=str, help='Path to input mesh file')
    parser.add_argument('outdir', type=str, help='Output directory to save results')
    parser.add_argument('nslices', type=int, help='Number of parallel slices')
    parser.add_argument('--axis', type=str, choices=['x', 'y', 'z'], default='y',
                       help='Axis along which to create parallel planes (default: z)')
    parser.add_argument('--visualize', action='store_true',
                       help='Display slicing information')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' does not exist.")
        return 1
    
    if args.nslices <= 0:
        print("Error: Number of slices must be positive.")
        return 1
    
    try:
        print(f"Slicing '{args.input}' with {args.nslices} parallel planes along {args.axis}-axis...")
        
        # Perform slicing
        csl = make_csl_from_mesh_parallel(args.input, args.outdir, args.nslices, args.axis)
        
        # Show results
        if args.visualize:
            visualize_slicing_info(csl, args.axis, args.nslices)
        
        # Count non-empty slices
        try:
            non_empty_slices = len([p for p in csl.planes if not p.is_empty()])
        except:
            non_empty_slices = len(csl.planes) if hasattr(csl, 'planes') else 0
        
        print(f"\n✓ Success! Generated CSL '{csl.modelname}' with {non_empty_slices} non-empty slices")
        print(f"✓ All artifacts saved to: {args.outdir}")
        print(f"\nYou can now run OReX with:")
        print(f"python Main.py ./Artifacts {args.outdir}/{csl.modelname}.csl --cuda_device 0")
        
    except Exception as e:
        print(f"Error during slicing: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
