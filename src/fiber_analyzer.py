import re
import numpy as np
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import tkinter as tk
from tkinter import filedialog
import os

def parse_wrl(file_path):
    """
    Parses a VRML (.wrl) file to extract all 3D point coordinates.

    Args:
        file_path (str): The path to the .wrl file.

    Returns:
        list: A list of [x, y, z] coordinates, or None if parsing fails.
    """
    all_points = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Regex to find 'point [' followed by coordinates until ']'
        # It handles numbers (including scientific notation) separated by spaces/commas/newlines
        point_blocks = re.findall(r'Coordinate\s*{\s*point\s*\[([^\]]*)\]', content, re.IGNORECASE | re.DOTALL)

        if not point_blocks:
            print(f"Warning: No 'Coordinate {{ point [...] }}' blocks found in {file_path}")
            return None

        for block in point_blocks:
            # Extract numbers (float or int, including scientific notation)
            # This regex finds sequences that look like numbers
            str_numbers = re.findall(r'[+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?', block)

            # Convert extracted strings to floats and group into triplets (x, y, z)
            try:
                numbers = [float(n) for n in str_numbers]
                if len(numbers) % 3 != 0:
                    print(f"Warning: Found non-triplet coordinate data in block: {block[:100]}...")
                    # Attempt to use as many full triplets as possible
                    num_triplets = len(numbers) // 3
                    numbers = numbers[:num_triplets * 3]

                points_in_block = [numbers[i:i+3] for i in range(0, len(numbers), 3)]
                all_points.extend(points_in_block)

            except ValueError as e:
                print(f"Error converting string to float in block: {block[:100]}... Error: {e}")
                continue # Skip this block if conversion fails

        if not all_points:
             print(f"Warning: No valid points extracted from {file_path}")
             return None

        print(f"Successfully extracted {len(all_points)} points from {len(point_blocks)} block(s).")
        return all_points

    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred during parsing: {e}")
        return None

def calculate_3d_line_properties(points):
    """
    Calculates the principal direction vector, mean point, and angles
    for a set of 3D points using PCA.

    Args:
        points (list or np.array): A list or array of [x, y, z] coordinates.

    Returns:
        dict: A dictionary containing 'mean_point', 'direction_vector',
              and 'angles_deg', or None if calculation fails.
    """
    if points is None or len(points) < 2:
        print("Error: Need at least two points for PCA.")
        return None

    try:
        points_array = np.array(points)
        mean_point = np.mean(points_array, axis=0)
        centered_points = points_array - mean_point

        # Perform PCA to find the principal direction
        pca = PCA(n_components=1)
        pca.fit(centered_points)

        # Direction vector (first principal component)
        direction_vector = pca.components_[0]

        # Ensure the vector is normalized (unit vector)
        direction_vector = direction_vector / np.linalg.norm(direction_vector)

        # Calculate angles with each axis (in degrees)
        # Use absolute value because arccos domain is [-1, 1],
        # and we are interested in the angle, not direction along the axis.
        # Clamp values slightly inside [-1, 1] due to potential floating point inaccuracies
        clamped_vector = np.clip(direction_vector, -1.0, 1.0)
        angles_rad = np.arccos(np.abs(clamped_vector))
        angles_deg = np.degrees(angles_rad)

        return {
            'mean_point': mean_point,
            'direction_vector': direction_vector,
            'angles_deg': {'x': angles_deg[0], 'y': angles_deg[1], 'z': angles_deg[2]}
        }
    except Exception as e:
        print(f"An error occurred during PCA calculation: {e}")
        return None

def plot_fiber_and_direction(points, properties):
    """
    Creates an interactive 3D plot of the fiber and its direction vector.

    Args:
        points (list): List of [x, y, z] coordinates for the fiber.
        properties (dict): Dictionary containing 'mean_point', 'direction_vector',
                           and 'angles_deg'.
    """
    if points is None or properties is None:
        print("Error: Cannot plot without valid points and properties.")
        return

    points_array = np.array(points)
    mean_point = properties['mean_point']
    direction_vector = properties['direction_vector']
    angles = properties['angles_deg']

    # Create the Plotly figure
    fig = go.Figure()

    # 1. Add the fiber trace (points connected by lines)
    fig.add_trace(go.Scatter3d(
        x=points_array[:, 0], y=points_array[:, 1], z=points_array[:, 2],
        mode='lines+markers',
        marker=dict(size=3, color='blue'),
        line=dict(color='lightblue', width=2),
        name='Fibra Nerviosa'
    ))

    # 2. Add the direction vector trace
    # Calculate endpoints for the direction vector line segment
    # Make the line length proportional to the spread of the data
    data_range = np.max(points_array, axis=0) - np.min(points_array, axis=0)
    scale_factor = np.linalg.norm(data_range) * 0.3 # Adjust scale as needed
    p1 = mean_point - direction_vector * scale_factor
    p2 = mean_point + direction_vector * scale_factor

    fig.add_trace(go.Scatter3d(
        x=[p1[0], mean_point[0], p2[0]], # Plot line through mean point
        y=[p1[1], mean_point[1], p2[1]],
        z=[p1[2], mean_point[2], p2[2]],
        mode='lines',
        line=dict(color='red', width=5),
        name='Vector Director (PCA)',
        visible=True # Initially visible
    ))

    # 3. Add the mean point marker
    fig.add_trace(go.Scatter3d(
        x=[mean_point[0]], y=[mean_point[1]], z=[mean_point[2]],
        mode='markers',
        marker=dict(size=6, color='red', symbol='diamond'),
        name='Punto Medio'
    ))


    # Configure layout and interactivity
    title_text = (f"Visualización de Fibra Nerviosa<br>"
                  f"Ángulos (grados): X={angles['x']:.2f}°, Y={angles['y']:.2f}°, Z={angles['z']:.2f}°<br>"
                  f"Vector Director: [{direction_vector[0]:.3f}, {direction_vector[1]:.3f}, {direction_vector[2]:.3f}]")

    fig.update_layout(
        title=title_text,
        scene=dict(
            xaxis_title='X Coordenada',
            yaxis_title='Y Coordenada',
            zaxis_title='Z Coordenada',
            aspectmode='data' # Use 'data' for true scaling, 'auto' or 'cube' otherwise
        ),
        margin=dict(l=0, r=0, b=0, t=60), # Adjust margins
        # Add buttons to toggle visibility of the direction vector (trace index 1)
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                buttons=list([
                    dict(
                        args=[{"visible": [True, True, True]}], # Fiber, Vector, Mean Pt
                        label="Mostrar Vector Dir.",
                        method="update"
                    ),
                    dict(
                        args=[{"visible": [True, False, True]}], # Fiber, Mean Pt (Hide Vector)
                        label="Ocultar Vector Dir.",
                        method="update"
                    )
                ]),
                pad={"r": 10, "t": 10},
                showactive=True,
                x=0.1,
                xanchor="left",
                y=1.1,
                yanchor="top"
            ),
        ]
    )

    # Show the plot in the default browser
    fig.show()

# --- Main Execution ---
if __name__ == "__main__":
    # Set up tkinter root window (needed for file dialog)
    root = tk.Tk()
    root.withdraw() # Hide the main tkinter window

    # Ask user to select a WRL file
    file_path = filedialog.askopenfilename(
        title="Selecciona el archivo VRML (.wrl)",
        filetypes=[("VRML files", "*.wrl"), ("All files", "*.*")]
    )

    if not file_path:
        print("No file selected. Exiting.")
    else:
        print(f"Processing file: {file_path}")
        # Parse the WRL file
        extracted_points = parse_wrl(file_path)

        if extracted_points:
            # Calculate properties
            line_properties = calculate_3d_line_properties(extracted_points)

            if line_properties:
                # Plot the results
                plot_fiber_and_direction(extracted_points, line_properties)
            else:
                print("Could not calculate line properties.")
        else:
            print("Could not extract points from the file.")

    # Keep the console open until the user presses Enter (optional)
    # input("Press Enter to exit...")
