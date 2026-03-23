#!/usr/bin/env python3
"""
VTK to OBJ Batch Converter - Fixed Version with Triangulation
Converts all .vtk files in a directory to .obj format with proper triangulation
"""

import os
import sys
import argparse
from pathlib import Path

def convert_vtk_to_obj_with_triangulation(input_file, output_file):
    """
    Convert VTK to OBJ with triangulation using PyVista
    """
    try:
        import pyvista as pv
        
        # Read the VTK file
        mesh = pv.read(input_file)
        
        # Triangulate the mesh to ensure only triangular cells
        # This converts any polygons to triangles
        triangulated_mesh = mesh.triangulate()
        
        # Use plotter to export as OBJ
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(triangulated_mesh)
        plotter.export_obj(output_file)
        plotter.close()
        
        print(f"✓ Converted: {os.path.basename(input_file)} -> {os.path.basename(output_file)}")
        return True
        
    except ImportError:
        print("❌ pyvista not installed. Install with: pip install pyvista")
        return False
    except Exception as e:
        print(f"✗ Error converting {os.path.basename(input_file)}: {str(e)}")
        return False

def convert_vtk_to_obj_with_meshio_triangulation(input_file, output_file):
    """
    Convert VTK to OBJ using meshio with triangulation
    """
    try:
        import meshio
        import numpy as np
        
        # Read VTK file with meshio
        mesh = meshio.read(input_file)
        
        # Extract points
        points = mesh.points
        
        # Process cells to ensure triangulation
        triangulated_cells = []
        
        for cell_block in mesh.cells:
            cell_type = cell_block.type
            cell_data = cell_block.data
            
            if cell_type == "triangle":
                # Already triangles, keep as is
                triangulated_cells.append(("triangle", cell_data))
            
            elif cell_type == "quad":
                # Convert quads to triangles
                # Split each quad into 2 triangles
                triangles = []
                for quad in cell_data:
                    # Triangle 1: vertices 0, 1, 2
                    triangles.append([quad[0], quad[1], quad[28]])
                    # Triangle 2: vertices 0, 2, 3
                    triangles.append([quad, quad[28], quad[29]])
                triangulated_cells.append(("triangle", np.array(triangles)))
            
            elif cell_type in ["polygon", "polyhedron"]:
                # For complex polygons, use a simple fan triangulation
                triangles = []
                for poly in cell_data:
                    if len(poly) >= 3:
                        # Fan triangulation from first vertex
                        for i in range(1, len(poly) - 1):
                            triangles.append([poly[0], poly[i], poly[i + 1]])
                if triangles:
                    triangulated_cells.append(("triangle", np.array(triangles)))
            
            else:
                # For other cell types, try to extract surface
                print(f"⚠️ Unsupported cell type '{cell_type}' - attempting surface extraction")
                continue
        
        # Create new mesh with only triangulated cells
        if triangulated_cells:
            triangulated_mesh = meshio.Mesh(points, triangulated_cells)
            meshio.write(output_file, triangulated_mesh)
            print(f"✓ Converted: {os.path.basename(input_file)} -> {os.path.basename(output_file)}")
            return True
        else:
            print(f"✗ No convertible cells found in {os.path.basename(input_file)}")
            return False
        
    except ImportError:
        print("❌ meshio not installed. Install with: pip install meshio")
        return False
    except Exception as e:
        print(f"✗ Error converting {os.path.basename(input_file)}: {str(e)}")
        return False

def convert_vtk_to_obj_with_vtk_triangulation(input_file, output_file):
    """
    Convert VTK to OBJ using pure VTK with triangulation
    """
    try:
        import vtk
        from vtk.util import numpy_support
        import numpy as np
        
        # Read VTK file
        if input_file.endswith('.vtk'):
            reader = vtk.vtkPolyDataReader()
        elif input_file.endswith('.vtu'):
            reader = vtk.vtkXMLUnstructuredGridReader()
        else:
            reader = vtk.vtkPolyDataReader()
        
        reader.SetFileName(input_file)
        reader.Update()
        
        # Get the data
        data = reader.GetOutput()
        
        # Apply triangle filter to ensure all cells are triangles
        triangle_filter = vtk.vtkTriangleFilter()
        triangle_filter.SetInputData(data)
        triangle_filter.Update()
        
        # Get triangulated data
        triangulated_data = triangle_filter.GetOutput()
        
        # Extract points and faces
        points = triangulated_data.GetPoints()
        polys = triangulated_data.GetPolys()
        
        # Write OBJ file manually
        with open(output_file, 'w') as obj_file:
            # Write vertices
            for i in range(points.GetNumberOfPoints()):
                point = points.GetPoint(i)
                obj_file.write(f"v {point[0]} {point[1]} {point[28]}\n")
            
            # Write faces
            polys.InitTraversal()
            id_list = vtk.vtkIdList()
            while polys.GetNextCell(id_list):
                if id_list.GetNumberOfIds() == 3:  # Triangle
                    face = [id_list.GetId(j) + 1 for j in range(3)]  # OBJ is 1-indexed
                    obj_file.write(f"f {face[0]} {face[1]} {face[2]}\n")
        
        print(f"✓ Converted: {os.path.basename(input_file)} -> {os.path.basename(output_file)}")
        return True
        
    except ImportError:
        print("❌ vtk not installed. Install with: pip install vtk")
        return False
    except Exception as e:
        print(f"✗ Error converting {os.path.basename(input_file)}: {str(e)}")
        return False

def batch_convert_vtk_to_obj(input_dir, output_dir, method="auto"):
    """
    Convert all VTK files using triangulation
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Find VTK files
    vtk_files = []
    for ext in ['.vtk', '.VTK']:
        vtk_files.extend(Path(input_dir).glob(f'*{ext}'))
    
    if not vtk_files:
        print(f"No .vtk files found in {input_dir}")
        return 0, 0
    
    print(f"Found {len(vtk_files)} VTK files to convert")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print("-" * 50)
    
    # Determine conversion methods with triangulation
    conversion_methods = []
    
    if method == "auto" or method == "pyvista":
        conversion_methods.append(("pyvista-triangulate", convert_vtk_to_obj_with_triangulation))
    
    if method == "auto" or method == "meshio":
        conversion_methods.append(("meshio-triangulate", convert_vtk_to_obj_with_meshio_triangulation))
    
    if method == "auto" or method == "vtk":
        conversion_methods.append(("vtk-triangulate", convert_vtk_to_obj_with_vtk_triangulation))
    
    successful = 0
    
    for vtk_file in vtk_files:
        obj_filename = vtk_file.stem + '.obj'
        output_file = Path(output_dir) / obj_filename
        
        # Try each conversion method until one succeeds
        converted = False
        for method_name, method_func in conversion_methods:
            if method_func(str(vtk_file), str(output_file)):
                converted = True
                break
            
        if converted:
            successful += 1
        else:
            print(f"✗ Failed to convert {vtk_file.name} with any available method")
    
    return successful, len(vtk_files)

def main():
    parser = argparse.ArgumentParser(
        description="Convert VTK files to OBJ format with triangulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Methods:
  auto     - Try all available methods (default)
  pyvista  - Use PyVista with triangulation
  meshio   - Use meshio with manual triangulation
  vtk      - Use pure VTK with triangle filter

Examples:
  python vtk_to_obj_converter.py input_folder output_folder
  python vtk_to_obj_converter.py input_folder output_folder --method pyvista
        """
    )
    
    parser.add_argument('input_dir', help='Directory containing VTK files')
    parser.add_argument('output_dir', help='Directory to save OBJ files')
    parser.add_argument('--method', choices=['auto', 'pyvista', 'meshio', 'vtk'], 
                       default='auto', help='Conversion method to use')
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist")
        sys.exit(1)
    
    # Perform conversion
    try:
        successful, total = batch_convert_vtk_to_obj(args.input_dir, args.output_dir, args.method)
        
        print("-" * 50)
        print(f"Conversion completed: {successful}/{total} files converted successfully")
        
        if successful == 0:
            print("\n📋 Installation Requirements:")
            print("pip install pyvista          # For PyVista method (recommended)")
            print("pip install meshio           # For meshio method")
            print("pip install vtk              # For pure VTK method")
            
    except KeyboardInterrupt:
        print("\nConversion interrupted by user")
        sys.exit(1)

if __name__ == '__main__':
    main()
