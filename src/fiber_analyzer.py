import re
import numpy as np
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import plotly.colors as pcolors
import tkinter as tk
from tkinter import filedialog, messagebox
import os
import sys # Import sys to explicitly exit

MAX_FILES = 50 # Maximum number of files allowed

# --- Helper function to adjust color brightness ---
def adjust_color_brightness(hex_color, factor):
    """
    Adjusts the brightness of a hex color string.

    Args:
        hex_color (str): Hex color string (e.g., '#RRGGBB').
        factor (float): Factor to multiply RGB values by.
                        < 1 darkens, > 1 lightens.

    Returns:
        str: Adjusted hex color string.
    """
    try:
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        new_rgb = tuple(min(255, max(0, int(c * factor))) for c in rgb)
        return f"#{new_rgb[0]:02x}{new_rgb[1]:02x}{new_rgb[2]:02x}"
    except Exception as e:
        print(f"Warning: Could not adjust color {hex_color}. Using original. Error: {e}")
        # Ensure the returned value always starts with #
        if not hex_color.startswith('#'):
             hex_color = '#' + hex_color
        return hex_color # Return original if conversion fails


def parse_wrl(file_path):
    """
    Parses a VRML (.wrl) file to extract 3D point coordinates,
    keeping points from different blocks separate.
    """
    all_segments = []
    try:
        # Use 'latin-1' or 'iso-8859-1' if 'utf-8' fails, common for older files
        encodings_to_try = ['utf-8', 'latin-1', 'iso-8859-1']
        content = None
        for enc in encodings_to_try:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                # print(f"Successfully read {os.path.basename(file_path)} with encoding {enc}")
                break # Stop if successful
            except UnicodeDecodeError:
                # print(f"Failed to decode {os.path.basename(file_path)} with {enc}")
                continue # Try next encoding
            except Exception as e_inner: # Catch other potential file reading errors
                print(f"Error reading file {os.path.basename(file_path)} with encoding {enc}: {e_inner}")
                return None # If any other read error occurs, fail parsing

        if content is None:
            print(f"Error: Could not decode file {os.path.basename(file_path)} with any attempted encoding.")
            messagebox.showerror("Error de Codificación", f"No se pudo decodificar el archivo:\n{os.path.basename(file_path)}\n\nAsegúrate de que sea un archivo VRML válido.")
            return None


        point_blocks = re.findall(r'Coordinate\s*{\s*point\s*\[([^\]]*)\]', content, re.IGNORECASE | re.DOTALL)
        if not point_blocks:
            print(f"Warning: No 'Coordinate {{ point [...] }}' blocks found in {file_path}")
            return None # Return None, but don't show messagebox here, handle in caller

        for i, block in enumerate(point_blocks):
            # Regex improved slightly for robustness with commas/whitespace
            str_numbers = re.findall(r'[+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?', block)
            segment_points = []
            try:
                numbers = [float(n) for n in str_numbers]
                if len(numbers) % 3 != 0:
                    print(f"Warning: Non-triplet data in block {i+1} of {os.path.basename(file_path)}. Using full triplets.")
                    num_triplets = len(numbers) // 3
                    if num_triplets == 0: continue
                    numbers = numbers[:num_triplets * 3]
                points_in_block = [numbers[j:j+3] for j in range(0, len(numbers), 3)]
                if points_in_block:
                    segment_points.extend(points_in_block)
            except ValueError as e:
                print(f"Error converting string to float in block {i+1} of {os.path.basename(file_path)}: {e}")
                messagebox.showwarning("Error de Parseo", f"Error al convertir números en el bloque {i+1} del archivo:\n{os.path.basename(file_path)}\n\nError: {e}\n\nSe omitirá este bloque.")
                continue # Skip block on conversion error
            if segment_points:
                 all_segments.append(segment_points)

        if not all_segments:
             # Don't show messagebox here if no points found, maybe file is valid but empty
             print(f"Warning: No valid points extracted from any block in {file_path}")
             return None # Return None if no segments were successfully parsed

        return all_segments
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        messagebox.showerror("Error de Archivo", f"No se encontró el archivo:\n{file_path}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred during parsing {os.path.basename(file_path)}: {e}")
        messagebox.showerror("Error Inesperado", f"Ocurrió un error inesperado al parsear el archivo:\n{os.path.basename(file_path)}\n\nError: {e}")
        return None


def calculate_3d_line_properties(segments):
    """
    Calculates the principal direction vector, mean point for a fiber.
    """
    all_points = [point for segment in segments for point in segment]
    if not all_points or len(all_points) < 2:
        print("Error: Need at least two points for PCA.")
        return None
    try:
        points_array = np.array(all_points)
        mean_point = np.mean(points_array, axis=0)
        centered_points = points_array - mean_point
        pca = PCA(n_components=1)
        pca.fit(centered_points)
        direction_vector = pca.components_[0]
        # Ensure normalization
        norm = np.linalg.norm(direction_vector)
        if norm < 1e-9: # Avoid division by zero if vector is tiny
             print("Warning: Direction vector norm is close to zero.")
             return None # Cannot determine direction
        direction_vector = direction_vector / norm
        return {'mean_point': mean_point, 'direction_vector': direction_vector, 'all_points': points_array}
    except Exception as e:
        print(f"An error occurred during PCA calculation: {e}")
        # Optionally show error to user
        # messagebox.showerror("Error de Cálculo PCA", f"Ocurrió un error durante el cálculo PCA:\n{e}")
        return None


def align_vectors(vectors):
    """Aligns vectors to point roughly in the same direction."""
    if not vectors: return []
    # Ensure input is a list of numpy arrays
    vectors = [np.array(v) for v in vectors if v is not None]
    if not vectors: return []

    reference_vector = vectors[0]
    aligned_vectors = [reference_vector]
    for v in vectors[1:]:
        # Check dot product; if negative, flip the vector
        if np.dot(v, reference_vector) < 0:
            aligned_vectors.append(-v)
        else:
            aligned_vectors.append(v)
    return aligned_vectors


def plot_multiple_fibers(fiber_data_list):
    """
    Creates an interactive 3D plot of multiple fibers and their direction vectors.
    Vector color is a darker shade of the fiber color.
    Visibility control via the legend.

    Args:
        fiber_data_list (list): List of fiber data dictionaries.
    """
    if not fiber_data_list:
        print("No fiber data to plot.")
        # No need for messagebox here, handled in caller
        return

    fig = go.Figure()
    fiber_colors = pcolors.qualitative.Plotly # Base colors for fibers

    all_individual_vectors = []
    all_points_combined = []
    processed_fibers_count = 0

    # --- Plot individual fibers and their vectors ---
    for i, fiber_data in enumerate(fiber_data_list):
        properties = fiber_data.get('properties')
        segments = fiber_data.get('segments')
        filename = fiber_data.get('filename', f'Fibra {i+1}') # Default name

        # Skip if essential data is missing for this fiber
        if not properties or not segments:
            print(f"Skipping fiber {filename} due to missing properties or segments.")
            continue

        # Assign base color for fiber and adjust for vector
        fiber_color = fiber_colors[i % len(fiber_colors)]
        vector_color = adjust_color_brightness(fiber_color, 0.7) # Make vector darker

        # Store data for overall calculation (only if properties exist)
        if 'direction_vector' in properties and 'all_points' in properties:
            all_individual_vectors.append(properties['direction_vector'])
            all_points_combined.extend(properties['all_points'])
            processed_fibers_count += 1 # Count only successfully processed fibers for title
        else:
             print(f"Warning: Missing direction_vector or all_points for {filename}. Cannot use for overall calculation.")
             continue # Skip plotting this fiber if properties are incomplete


        # Plot fiber segments
        for seg_idx, segment in enumerate(segments):
            segment_array = np.array(segment)
            is_first_segment = (seg_idx == 0)
            # Only plot if segment has points
            if segment_array.ndim == 2 and segment_array.shape[0] > 0:
                if len(segment_array) > 1:
                    fig.add_trace(go.Scatter3d(
                        x=segment_array[:, 0], y=segment_array[:, 1], z=segment_array[:, 2],
                        mode='lines', line=dict(color=fiber_color, width=2),
                        name=filename if is_first_segment else None,
                        legendgroup=filename, showlegend=is_first_segment
                    ))
                elif len(segment_array) == 1:
                     fig.add_trace(go.Scatter3d(
                        x=segment_array[:, 0], y=segment_array[:, 1], z=segment_array[:, 2],
                        mode='markers', marker=dict(size=3, color=fiber_color),
                        name=filename if is_first_segment else None,
                        legendgroup=filename, showlegend=is_first_segment
                    ))

        # Plot individual direction vector
        mean_pt = properties['mean_point']
        dir_vec = properties['direction_vector']
        # Ensure all_points is available and not empty before calculating range
        if 'all_points' in properties and len(properties['all_points']) > 0:
            fiber_points_array = np.array(properties['all_points'])
            fiber_range = np.ptp(fiber_points_array, axis=0) # Peak-to-peak range
            valid_fiber_range = fiber_range[fiber_range > 1e-6]
            scale = np.linalg.norm(valid_fiber_range) * 0.4 if valid_fiber_range.size > 0 else 10
        else:
            scale = 10 # Default scale if points are missing or degenerate

        p1 = mean_pt - dir_vec * scale
        p2 = mean_pt + dir_vec * scale
        fig.add_trace(go.Scatter3d(
            x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]],
            mode='lines', line=dict(color=vector_color, width=4),
            name=f"Vector {filename}",
            legendgroup=f"vector_{filename}", showlegend=True
        ))

    # --- Calculate and plot overall orientation ---
    if processed_fibers_count > 0 and all_points_combined:
        aligned_vectors = align_vectors(all_individual_vectors)
        overall_direction = np.zeros(3)
        mean_vector = np.mean(aligned_vectors, axis=0) if aligned_vectors else np.zeros(3)

        if np.linalg.norm(mean_vector) > 1e-6:
             overall_direction = mean_vector / np.linalg.norm(mean_vector)
        elif aligned_vectors: # Fallback to PCA only if mean is zero but vectors exist
             print("Warning: Mean direction vector is close to zero. Using PCA on vectors instead.")
             try:
                 pca_vectors = PCA(n_components=1)
                 pca_vectors.fit(np.array(aligned_vectors))
                 overall_direction = pca_vectors.components_[0]
                 # Ensure consistent direction with the first aligned vector
                 if np.dot(overall_direction, aligned_vectors[0]) < 0:
                     overall_direction = -overall_direction
             except Exception as pca_err:
                 print(f"Error during PCA fallback for overall direction: {pca_err}")
                 overall_direction = np.zeros(3) # Reset on error
        else:
             print("Warning: Could not determine overall direction (no valid individual vectors).")

        # Only plot if overall direction is non-zero
        if np.linalg.norm(overall_direction) > 1e-6:
            overall_mean_point = np.mean(np.array(all_points_combined), axis=0)
            combined_range = np.ptp(np.array(all_points_combined), axis=0) # Peak-to-peak
            valid_combined_range = combined_range[combined_range > 1e-6]
            overall_scale = np.linalg.norm(valid_combined_range) * 0.5 if valid_combined_range.size > 0 else 20

            p1_overall = overall_mean_point - overall_direction * overall_scale
            p2_overall = overall_mean_point + overall_direction * overall_scale

            fig.add_trace(go.Scatter3d(
                x=[p1_overall[0], p2_overall[0]], y=[p1_overall[1], p2_overall[1]], z=[p1_overall[2], p2_overall[2]],
                mode='lines', line=dict(color='black', width=8),
                name='Dirección General Promedio', showlegend=True
            ))
            print(f"Overall Direction Vector (Mean or PCA): {overall_direction}")
        else:
            print("Skipping plot of overall direction vector as it could not be determined.")

    # --- Configure layout ---
    fig.update_layout(
        title=f"Visualización de {processed_fibers_count} Fibras Nerviosas Procesadas", # Updated title
        scene=dict(
            xaxis_title='X Coordenada', yaxis_title='Y Coordenada', zaxis_title='Z Coordenada',
            aspectmode='data', camera=dict(up=dict(x=0, y=1, z=0))
        ),
        margin=dict(l=10, r=10, b=10, t=50),
        legend=dict(
            title="Elementos (clic para ocultar/mostrar):",
            yanchor="top", y=0.99, xanchor="left", x=0.01,
            traceorder='normal'
        )
    )

    # --- Show the plot ---
    # This call opens the browser. The script continues after this.
    fig.show()


# --- GUI Function ---
def select_and_process_files(root_window): # Pass root window reference
    """Handles multiple file selection, processing, plotting, and closes GUI."""
    file_paths = filedialog.askopenfilenames(
        title=f"Selecciona hasta {MAX_FILES} archivos VRML (.wrl)",
        filetypes=[("VRML files", "*.wrl"), ("All files", "*.*")]
    )
    if not file_paths:
        print("No files selected.");
        # Don't destroy root if no file was selected, allow user to try again
        return
    if len(file_paths) > MAX_FILES:
        messagebox.showerror("Demasiados Archivos", f"Por favor, selecciona un máximo de {MAX_FILES} archivos.");
        return # Allow user to try again

    print(f"Selected {len(file_paths)} files. Processing...")
    fiber_data_list = []
    failed_files = []
    successfully_parsed_count = 0

    for file_path in file_paths:
        filename = os.path.basename(file_path)
        print(f"  Processing: {filename}")
        extracted_segments = parse_wrl(file_path) # parse_wrl handles its own errors/warnings

        if extracted_segments:
            successfully_parsed_count += 1
            line_properties = calculate_3d_line_properties(extracted_segments)
            if line_properties:
                fiber_data_list.append({'filename': filename, 'segments': extracted_segments, 'properties': line_properties})
            else:
                print(f"    -> Failed to calculate properties for {filename}")
                # Don't add to failed_files here if parsing worked but calc failed,
                # it just means this fiber won't contribute to overall direction.
                # Add a placeholder to show the fiber geometry if desired? No, keep it simple.
        else:
            print(f"    -> Failed to parse or no points found in {filename}")
            failed_files.append(filename) # Add to failed only if parsing itself failed

    print(f"Successfully parsed {successfully_parsed_count} out of {len(file_paths)} files.")
    if failed_files:
        # Show warning only if there were actual parsing failures
        messagebox.showwarning("Archivos Fallidos", f"No se pudieron parsear o encontrar puntos en los siguientes archivos:\n\n" + "\n".join(list(set(failed_files))))

    # Plot the results ONLY if at least one fiber was fully processed (parsing + properties)
    if fiber_data_list:
        print(f"Plotting {len(fiber_data_list)} fibers with calculated properties...")
        plot_multiple_fibers(fiber_data_list)
        # --- Close the Tkinter window AFTER showing the plot ---
        print("Plot shown in browser. Closing GUI window.")
        root_window.destroy() # Close the Tkinter window
        # sys.exit() # Optionally force script exit if needed

    elif successfully_parsed_count > 0:
         messagebox.showinfo("Información", "Se parsearon algunos archivos, pero no se pudieron calcular propiedades para ninguno.")
         # Keep GUI open to allow trying again
    else: # No files parsed successfully
         messagebox.showinfo("Información", "No se encontraron datos válidos en los archivos seleccionados.")
         # Keep GUI open to allow trying again


# --- Main Execution ---
if __name__ == "__main__":
    root = tk.Tk() # Create the main window instance
    root.title("Analizador Múltiple Fibras WRL")
    root.geometry("350x100")

    frame = tk.Frame(root, padx=20, pady=20)
    frame.pack(expand=True, fill=tk.BOTH)

    # Pass the 'root' window to the command function using lambda
    select_button = tk.Button(
        frame, text=f"Seleccionar Archivos WRL (max {MAX_FILES})...",
        # Use lambda to pass the root window reference to the function
        command=lambda: select_and_process_files(root),
        width=30
    )
    select_button.pack(pady=10)

    # Start the Tkinter event loop - this keeps the window open
    root.mainloop()

    # Code here will execute after the Tkinter window is destroyed
    print("Tkinter GUI closed. Script might terminate now.")

