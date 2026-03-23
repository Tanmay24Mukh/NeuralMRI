#!/usr/bin/env python3
"""
VTK to CSL Converter
Converts VTK mesh files to CSL format for OReX neural reconstruction
"""

import argparse
import os
import sys
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import trimesh
from matplotlib.path import Path
from shapely.geometry import LinearRing
from tqdm import tqdm

# Add current directory to path to use OReX modules
sys.path.append('.')

# Import OReX modules - make sure these files are in your current directory
try:
    from Dataset.CSL import CSL, ConnectedComponent, Plane
    from Dataset.Helpers import plane_origin_from_params
except ImportError as e:
    print(f"Error importing OReX modules: {e}")
    print("Make sure the OReX Dataset files are in your current directory")
    sys.exit(1)

class VTKToCSLConverter:
    def __init__(self, vtk_file_path, output_dir, n_slices=15):
        self.vtk_file_path = vtk_file_path
        self.output_dir = output_dir
        self.n_slices = n_slices
        self.model_name = os.path.splitext(os.path.basename(vtk_file_path))[0]
        
    def load_vtk_mesh(self):
        """Load VTK mesh file and convert to vertices/faces format"""
        # Determine VTK file format
        if self.vtk_file_path.endswith('.vtk'):
            reader = vtk.vtkUnstructuredGridReader()
        elif self.vtk_file_path.endswith('.vtu'):
            reader = vtk.vtkXMLUnstructuredGridReader()
        elif self.vtk_file_path.endswith('.vtp'):
            reader = vtk.vtkXMLPolyDataReader()
        elif self.vtk_file_path.endswith('.ply'):
            reader = vtk.vtkPLYReader()
        elif self.vtk_file_path.endswith('.stl'):
            reader = vtk.vtkSTLReader()
        else:
            # Try generic reader
            reader = vtk.vtkDataSetReader()
        
        reader.SetFileName(self.vtk_file_path)
        reader.Update()
        
        # Get the data
        data = reader.GetOutput()
        
        # Convert to polydata if needed
        if not isinstance(data, vtk.vtkPolyData):
            geometry_filter = vtk.vtkDataSetSurfaceFilter()
            geometry_filter.SetInputData(data)
            geometry_filter.Update()
            data = geometry_filter.GetOutput()
        
        # Extract vertices
        points = data.GetPoints()
        vertices = vtk_to_numpy(points.GetData())
        
        # Extract faces
        cells = data.GetPolys()
        faces = []
        cells.InitTraversal()
        id_list = vtk.vtkIdList()
        while cells.GetNextCell(id_list):
            face = [id_list.GetId(i) for i in range(id_list.GetNumberOfIds())]
            if len(face) >= 3:  # Only triangles or higher polygons
                faces.append(face[:3] if len(face) > 3 else face)  # Convert to triangles
        
        return np.array(vertices), np.array(faces)
    
    def normalize_mesh(self, vertices, faces):
        """Normalize mesh to fit in unit cube centered at origin"""
        # Center the mesh
        center = np.mean(vertices, axis=0)
        vertices_centered = vertices - center
        
        # Scale to fit in unit cube
        scale = 1.1 * np.max(np.abs(vertices_centered))
        if scale > 0:
            vertices_normalized = vertices_centered / scale
        else:
            vertices_normalized = vertices_centered
        
        return vertices_normalized, faces
    
    def generate_random_planes(self):
        """Generate random slicing planes"""
        plane_normals = np.random.randn(self.n_slices, 3)
        plane_normals = plane_normals / np.linalg.norm(plane_normals, axis=1)[:, None]
        
        # Generate random distances from origin
        ds = (np.random.random(self.n_slices) * 2 - 1) * 0.8  # Keep within [-0.8, 0.8]
        
        return plane_normals, ds
    
    def slice_mesh_with_planes(self, vertices, faces, plane_normals, ds):
        """Slice mesh with given planes using trimesh"""
        # Convert to trimesh format
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        
        plane_origins = [plane_origin_from_params((*n, d)) for n, d in zip(plane_normals, ds)]
        
        cross_sections = []
        for origin, normal in tqdm(zip(plane_origins, plane_normals), total=len(plane_origins), desc="Slicing mesh"):
            try:
                # Use trimesh to get cross section
                section = mesh.section(plane_origin=origin, plane_normal=normal)
                if section is not None:
                    # Convert to list of polylines
                    if hasattr(section, 'entities'):
                        polylines = []
                        for entity in section.entities:
                            if hasattr(entity, 'points'):
                                # Get 3D points from 2D section
                                points_2d = section.vertices[entity.points]
                                # Convert back to 3D by projecting onto the plane
                                points_3d = self.project_2d_to_3d(points_2d, origin, normal)
                                polylines.append(points_3d)
                        cross_sections.append(polylines)
                    else:
                        cross_sections.append([])
                else:
                    cross_sections.append([])
            except Exception as e:
                print(f"Warning: Failed to slice plane {len(cross_sections)}: {e}")
                cross_sections.append([])
        
        return cross_sections
    
    def project_2d_to_3d(self, points_2d, plane_origin, plane_normal):
        """Project 2D points back to 3D plane"""
        # Create orthonormal basis for the plane
        u = np.array([1, 0, 0])
        if abs(np.dot(u, plane_normal)) > 0.9:
            u = np.array([0, 1, 0])
        
        u = u - np.dot(u, plane_normal) * plane_normal
        u = u / np.linalg.norm(u)
        v = np.cross(plane_normal, u)
        
        # Convert 2D points to 3D
        points_3d = []
        for p2d in points_2d:
            p3d = plane_origin + p2d[0] * u + p2d[1] * v
            points_3d.append(p3d)
        
        return np.array(points_3d)
    
    def create_csl_from_sections(self, plane_normals, ds, cross_sections):
        """Create CSL object from cross sections"""
        def plane_generator(csl):
            planes = []
            plane_id = 1
            
            for normal, d, sections in zip(plane_normals, ds, cross_sections):
                if len(sections) > 0 and any(len(section) > 2 for section in sections):
                    plane_params = (*normal, d)
                    
                    # Collect all vertices from all sections
                    all_vertices = []
                    connected_components = []
                    
                    for section_idx, section in enumerate(sections):
                        if len(section) > 2:
                            start_idx = len(all_vertices)
                            all_vertices.extend(section)
                            
                            # Create connected component
                            vertex_indices = list(range(start_idx, start_idx + len(section)))
                            # Label 1 for inside, assuming all sections are boundaries
                            cc = ConnectedComponent(-1, 1, vertex_indices)
                            connected_components.append(cc)
                    
                    if all_vertices:
                        vertices_array = np.array(all_vertices)
                        plane = Plane(plane_id, plane_params, vertices_array, connected_components, csl)
                        planes.append(plane)
                        plane_id += 1
            
            return planes
        
        return CSL(self.model_name, plane_generator, n_labels=2)
    
    def convert(self):
        """Main conversion function"""
        print(f"Loading VTK mesh: {self.vtk_file_path}")
        vertices, faces = self.load_vtk_mesh()
        print(f"Loaded mesh with {len(vertices)} vertices and {len(faces)} faces")
        
        # Normalize mesh
        vertices, faces = self.normalize_mesh(vertices, faces)
        print("Mesh normalized")
        
        # Generate random slicing planes
        print(f"Generating {self.n_slices} random slicing planes")
        plane_normals, ds = self.generate_random_planes()
        
        # Slice mesh
        print("Slicing mesh...")
        cross_sections = self.slice_mesh_with_planes(vertices, faces, plane_normals, ds)
        
        # Create CSL
        print("Creating CSL format...")
        csl = self.create_csl_from_sections(plane_normals, ds, cross_sections)
        
        # Save outputs
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Save CSL file
        csl_path = os.path.join(self.output_dir, f"{self.model_name}.csl")
        csl.to_file(csl_path)
        print(f"CSL file saved: {csl_path}")
        
        # Save PLY visualization
        ply_path = os.path.join(self.output_dir, f"{self.model_name}_slices.ply")
        csl.to_ply(ply_path)
        print(f"PLY visualization saved: {ply_path}")
        
        # Save original mesh as STL
        original_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        stl_path = os.path.join(self.output_dir, f"{self.model_name}_original.stl")
        original_mesh.export(stl_path)
        print(f"Original mesh saved: {stl_path}")
        
        # Print statistics
        non_empty_planes = [p for p in csl.planes if not p.is_empty]
        print(f"\nConversion complete!")
        print(f"Model: {csl.model_name}")
        print(f"Non-empty slices: {len(non_empty_planes)}/{self.n_slices}")
        print(f"Total edges: {len(csl)}")
        
        return csl_path

def convert_vtk_to_csl(file_path, output_dir="./output", n_slices=32, seed=42):
    """
    Convert a VTK file to CSL format
    
    Args:
        file_path (str): Path to the VTK file
        output_dir (str): Output directory
        n_slices (int): Number of slicing planes
        seed (int): Random seed for reproducible results
    
    Returns:
        str: Path to the generated CSL file
    """
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Check input file exists
    if not os.path.exists(file_path):
        print(f"Error: Input file {file_path} not found")
        return None
    
    # Create converter and convert
    converter = VTKToCSLConverter(file_path, output_dir, n_slices)
    csl_path = converter.convert()
    
    print(f"\nTo use with OReX, run:")
    print(f"python3 Main.py ./output_reconstruction {csl_path} --cuda_device 0")
    
    return csl_path

def main():
    """Main function for command line usage"""
    parser = argparse.ArgumentParser(description='Convert VTK mesh to CSL format for OReX')
    parser.add_argument('input_vtk', help='Path to input VTK file')
    parser.add_argument('output_dir', help='Output directory for CSL and other files')
    parser.add_argument('--n_slices', type=int, default=15, help='Number of slicing planes (default: 15)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducible slicing')
    
    args = parser.parse_args()
    
    # Convert using the provided arguments
    convert_vtk_to_csl(args.input_vtk, args.output_dir, args.n_slices, args.seed)

if __name__ == '__main__':
    main()
