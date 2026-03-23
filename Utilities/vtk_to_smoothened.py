# import pyvista as pv
# from pathlib import Path

# # Define input and output folders
# input_folder = Path('/home/neilgautam.24/EgoResearch/baseline_codes/OReX/real_data')  # Replace with your input folder path
# output_folder = Path('/home/neilgautam.24/EgoResearch/baseline_codes/OReX/real_data_smooth')  # Replace with your output folder path

# # Create output folder if it doesn't exist
# output_folder.mkdir(parents=True, exist_ok=True)

# # Get all VTK files in the input folder
# vtk_files = list(input_folder.glob('*.vtk'))

# # Process each VTK file
# for vtk_file in vtk_files:
#     print(f'Processing: {vtk_file.name}')
    
#     try:
#         # Read the VTK file
#         mesh = pv.read(vtk_file)
        
#         # Extract the surface geometry
#         surface = mesh.extract_geometry()
        
#         # Apply Laplacian smoothing
#         smooth_mesh = surface.smooth(
#             n_iter=100,
#             relaxation_factor=0.01,
#             feature_smoothing=False,
#             boundary_smoothing=True
#         )
        
#         # Create output filename (change extension from .vtk to .obj)
#         output_filename = output_folder / f'{vtk_file.stem}_smoothed.obj'
        
#         # Save as OBJ file
#         pv.save_meshio(str(output_filename), smooth_mesh)
        
#         print(f'Saved: {output_filename.name}')
        
#     except Exception as e:
#         print(f'Error processing {vtk_file.name}: {str(e)}')

# print(f'\nProcessing complete! Processed {len(vtk_files)} files.')



# import pyvista as pv
# import trimesh
# from pathlib import Path
# import numpy as np

# # Define input and output folders
# input_folder = Path('/home/neilgautam.24/EgoResearch/baseline_codes/OReX/real_data')
# output_folder = Path('/home/neilgautam.24/EgoResearch/baseline_codes/OReX/real_data_smooth')

# # Create output folder if it doesn't exist
# output_folder.mkdir(parents=True, exist_ok=True)

# # Get all VTK files in the input folder
# vtk_files = list(input_folder.glob('*.vtk'))

# # Track success and failures
# success_count = 0
# failure_count = 0

# # Process each VTK file
# for vtk_file in vtk_files:
#     print(f'Processing: {vtk_file.name}')
    
#     try:
#         # Read the VTK file with PyVista
#         mesh = pv.read(vtk_file)
        
#         # Check if mesh is empty
#         if mesh.n_points == 0 or mesh.n_cells == 0:
#             print(f'Skipping {vtk_file.name}: Empty mesh')
#             failure_count += 1
#             continue
        
#         # Extract surface and clean
#         surface = mesh.extract_surface()
#         cleaned = surface.clean()
        
#         if cleaned.n_points == 0 or cleaned.n_cells == 0:
#             print(f'Skipping {vtk_file.name}: Empty after cleaning')
#             failure_count += 1
#             continue
        
#         # Convert PyVista mesh to trimesh
#         # Extract vertices and faces
#         vertices = np.array(cleaned.points)
        
#         # Get faces - PyVista stores faces as [n_points, p0, p1, p2, ...]
#         faces_raw = cleaned.faces.reshape(-1)
#         faces = []
#         i = 0
#         while i < len(faces_raw):
#             n_points = faces_raw[i]
#             if n_points >= 3:
#                 # For polygons with more than 3 vertices, take first 3 (simple triangulation)
#                 face_indices = faces_raw[i+1:i+1+n_points]
#                 if n_points == 3:
#                     faces.append(face_indices)
#                 else:
#                     # Simple fan triangulation for polygons
#                     for j in range(1, n_points - 1):
#                         faces.append([face_indices[0], face_indices[j], face_indices[j+1]])
#             i += n_points + 1
        
#         if len(faces) == 0:
#             print(f'Skipping {vtk_file.name}: No valid faces')
#             failure_count += 1
#             continue
        
#         faces = np.array(faces)
        
#         # Create trimesh object (automatically ensures triangular mesh)
#         tri_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
        
#         # Apply Laplacian smoothing
#         trimesh.smoothing.filter_laplacian(tri_mesh, iterations=100, lamb=0.01)
        
#         # Check if mesh is still valid
#         if len(tri_mesh.vertices) == 0 or len(tri_mesh.faces) == 0:
#             print(f'Skipping {vtk_file.name}: Empty after smoothing')
#             failure_count += 1
#             continue
        
#         # Save as OBJ
#         output_filename = output_folder / f'{vtk_file.stem}_smoothed.obj'
#         tri_mesh.export(str(output_filename))
        
#         print(f'✓ Saved: {output_filename.name}')
#         success_count += 1
        
#     except Exception as e:
#         print(f'✗ Error processing {vtk_file.name}: {str(e)}')
#         failure_count += 1

# print(f'\n{"="*50}')
# print(f'Processing complete!')
# print(f'Successfully processed: {success_count}/{len(vtk_files)} files')
# print(f'Failed: {failure_count}/{len(vtk_files)} files')
# print(f'{"="*50}')


# import pyvista as pv
# import trimesh
# from pathlib import Path
# import numpy as np

# # Define input and output folders
# input_folder = Path('/home/neilgautam.24/EgoResearch/baseline_codes/OReX/real_data')
# output_folder = Path('/home/neilgautam.24/EgoResearch/baseline_codes/OReX/real_data_test')

# # Create output folder if it doesn't exist
# output_folder.mkdir(parents=True, exist_ok=True)

# # Get all VTK files in the input folder
# vtk_files = list(input_folder.glob('*.vtk'))

# # Track success and failures
# success_count = 0
# failure_count = 0

# # Process each VTK file
# for vtk_file in vtk_files:
#     print(f'Processing: {vtk_file.name}')
    
#     try:
#         # Read the VTK file with PyVista
#         mesh = pv.read(vtk_file)
        
#         # Check if mesh is empty
#         if mesh.n_points == 0 or mesh.n_cells == 0:
#             print(f'Skipping {vtk_file.name}: Empty mesh')
#             failure_count += 1
#             continue
        
#         # Extract surface, triangulate, and clean
#         surface = mesh.extract_surface()
        
#         # Force triangulation in PyVista before conversion
#         triangulated = surface.triangulate()
#         cleaned = triangulated.clean()
        
#         if cleaned.n_points == 0 or cleaned.n_cells == 0:
#             print(f'Skipping {vtk_file.name}: Empty after cleaning')
#             failure_count += 1
#             continue
        
#         # Convert PyVista mesh to trimesh
#         vertices = np.array(cleaned.points)
        
#         # Get faces - after triangulate(), all faces should be triangles
#         faces_raw = cleaned.faces.reshape(-1)
#         faces = []
#         i = 0
#         while i < len(faces_raw):
#             n_points = faces_raw[i]
#             if n_points >= 3:
#                 face_indices = faces_raw[i+1:i+1+n_points]
#                 if n_points == 3:
#                     faces.append(face_indices)
#                 else:
#                     # Fallback fan triangulation for any remaining non-triangular faces
#                     for j in range(1, n_points - 1):
#                         faces.append([face_indices[0], face_indices[j], face_indices[j+1]])
#             i += n_points + 1
        
#         if len(faces) == 0:
#             print(f'Skipping {vtk_file.name}: No valid faces after triangulation')
#             failure_count += 1
#             continue
        
#         faces = np.array(faces)
        
#         # Create trimesh object
#         tri_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
        
#         # Apply Taubin smoothing (better than Laplacian - prevents shrinkage)
#         # Increased iterations for stronger smoothing
#         trimesh.smoothing.filter_taubin(
#             tri_mesh, 
#             lamb=0.5,      # Controls smoothing amount (0.0-1.0)
#             nu=0.53,       # Controls anti-shrinkage (prevents volume loss)
#             iterations=200 # Increased from 100 for more smoothing
#         )
        
#         # Check if mesh is still valid
#         if len(tri_mesh.vertices) == 0 or len(tri_mesh.faces) == 0:
#             print(f'Skipping {vtk_file.name}: Empty after smoothing')
#             failure_count += 1
#             continue
        
#         # Save as OBJ
#         output_filename = output_folder / f'{vtk_file.stem}_smoothed.obj'
#         tri_mesh.export(str(output_filename))
        
#         print(f'✓ Saved: {output_filename.name}')
#         success_count += 1
        
#     except Exception as e:
#         print(f'✗ Error processing {vtk_file.name}: {str(e)}')
#         failure_count += 1

# print(f'\n{"="*50}')
# print(f'Processing complete!')
# print(f'Successfully processed: {success_count}/{len(vtk_files)} files')
# print(f'Failed: {failure_count}/{len(vtk_files)} files')
# print(f'{"="*50}')



import pyvista as pv
import trimesh
from pathlib import Path
import numpy as np

# Define input and output folders
input_folder = Path('/home/neilgautam.24/EgoResearch/baseline_codes/OReX/real_data')
output_folder = Path('/home/neilgautam.24/EgoResearch/baseline_codes/OReX/real_data_smooth')

# Create output folder if it doesn't exist
output_folder.mkdir(parents=True, exist_ok=True)

# Get all VTK files in the input folder
vtk_files = list(input_folder.glob('*.vtk'))

# Track success and failures
success_count = 0
failure_count = 0

# Process each VTK file
for vtk_file in vtk_files:
    print(f'Processing: {vtk_file.name}')
    
    try:
        # Read the VTK file with PyVista
        mesh = pv.read(vtk_file)
        
        # Check if mesh is empty
        if mesh.n_points == 0 or mesh.n_cells == 0:
            print(f'Skipping {vtk_file.name}: Empty mesh')
            failure_count += 1
            continue
        
        # Extract surface and triangulate
        surface = mesh.extract_surface()
        triangulated = surface.triangulate()
        
        if triangulated.n_points == 0 or triangulated.n_cells == 0:
            print(f'Skipping {vtk_file.name}: Empty after triangulation')
            failure_count += 1
            continue
        
        # Convert PyVista mesh to trimesh
        vertices = np.array(triangulated.points)
        
        # Get faces - after triangulate(), all faces should be triangles
        faces_raw = triangulated.faces.reshape(-1)
        faces = []
        i = 0
        while i < len(faces_raw):
            n_points = faces_raw[i]
            if n_points >= 3:
                face_indices = faces_raw[i+1:i+1+n_points]
                if n_points == 3:
                    faces.append(face_indices)
                else:
                    # Fallback fan triangulation for any remaining non-triangular faces
                    for j in range(1, n_points - 1):
                        faces.append([face_indices[0], face_indices[j], face_indices[j+1]])
            i += n_points + 1
        
        if len(faces) == 0:
            print(f'Skipping {vtk_file.name}: No valid faces after triangulation')
            failure_count += 1
            continue
        
        faces = np.array(faces)
        
        # Create trimesh object (process=True handles cleanup automatically)
        tri_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
        
        # Check if trimesh processing removed everything
        if len(tri_mesh.vertices) == 0 or len(tri_mesh.faces) == 0:
            print(f'Skipping {vtk_file.name}: Invalid mesh geometry')
            failure_count += 1
            continue
        
        # Apply Taubin smoothing (better than Laplacian - prevents shrinkage)
        trimesh.smoothing.filter_taubin(
            tri_mesh, 
            lamb=0.5,      # Controls smoothing amount (0.0-1.0)
            nu=0.53,       # Controls anti-shrinkage (prevents volume loss)
            iterations=200 # Increased for stronger smoothing
        )
        
        # Final check after smoothing
        if len(tri_mesh.vertices) == 0 or len(tri_mesh.faces) == 0:
            print(f'Skipping {vtk_file.name}: Empty after smoothing')
            failure_count += 1
            continue
        
        # Save as OBJ
        output_filename = output_folder / f'{vtk_file.stem}_smoothed.obj'
        tri_mesh.export(str(output_filename))
        
        print(f'✓ Saved: {output_filename.name}')
        success_count += 1
        
    except Exception as e:
        print(f'✗ Error processing {vtk_file.name}: {str(e)}')
        failure_count += 1

print(f'\n{"="*50}')
print(f'Processing complete!')
print(f'Successfully processed: {success_count}/{len(vtk_files)} files')
print(f'Failed: {failure_count}/{len(vtk_files)} files')
print(f'{"="*50}')
