import numpy as np
import plotly.graph_objects as go
import plotly.colors as pcolors
from sklearn.decomposition import PCA # Needed for PCA fallback
from analysis import align_vectors # Import from sibling module

# --- Helper function to adjust color brightness ---
def adjust_color_brightness(hex_color, factor):
    """
    Adjusts the brightness of a hex color string.
    Handles potential errors during conversion.
    """
    try:
        hex_color = hex_color.lstrip('#')
        # Ensure hex_color is 6 characters long, pad if needed (though unlikely for plotly colors)
        if len(hex_color) != 6:
                raise ValueError("Invalid hex color format")

        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        new_rgb = tuple(min(255, max(0, int(c * factor))) for c in rgb)
        return f"#{new_rgb[0]:02x}{new_rgb[1]:02x}{new_rgb[2]:02x}"
    except Exception as e:
        print(f"Warning: Could not adjust color '{hex_color}'. Using original. Error: {e}")
        # Return original color, ensuring it starts with #
        if not hex_color.startswith('#'):
            hex_color = '#' + hex_color
        # Ensure it's a valid 6-digit hex if possible, otherwise fallback might be needed
        if len(hex_color) == 7: # Check if it's like #RRGGBB
                return hex_color
        else:
                return '#CCCCCC' # Fallback to gray if original is invalid


def plot_multiple_fibers(fiber_data_list):
    """
    Creates an interactive 3D plot of multiple fibers and their direction vectors.
    Vector color is a darker shade of the fiber color.
    Visibility control via the legend.

    Args:
        fiber_data_list (list): A list of dictionaries, where each dict contains
                                'filename', 'segments', and 'properties' for a fiber.
                                Assumes 'properties' contains 'mean_point',
                                'direction_vector', and 'all_points'.
    """
    if not fiber_data_list:
        print("No fiber data to plot.")
        # Caller (GUI) should inform the user
        return

    fig = go.Figure()
    fiber_colors = pcolors.qualitative.Plotly # Base colors for fibers

    all_individual_vectors = []
    all_points_combined = []
    processed_fibers_count = 0 # Count fibers successfully added to plot

    # --- Plot individual fibers and their vectors ---
    for i, fiber_data in enumerate(fiber_data_list):
        # Safely get data, providing defaults or skipping if essential parts are missing
        properties = fiber_data.get('properties')
        segments = fiber_data.get('segments')
        filename = fiber_data.get('filename', f'Fibra {i+1}')

        # Skip this fiber if essential properties or segments are missing
        if not properties or not segments or 'mean_point' not in properties or \
            'direction_vector' not in properties or 'all_points' not in properties:
            print(f"Skipping fiber '{filename}' due to missing essential data.")
            continue

        # Assign base color for fiber and adjust for vector
        fiber_color = fiber_colors[i % len(fiber_colors)]
        vector_color = adjust_color_brightness(fiber_color, 0.7) # Make vector darker

        # Store data for overall calculation
        all_individual_vectors.append(properties['direction_vector'])
        all_points_combined.extend(properties['all_points'])
        processed_fibers_count += 1

        # Plot fiber segments
        for seg_idx, segment in enumerate(segments):
            segment_array = np.array(segment)
            is_first_segment = (seg_idx == 0)
            # Check if segment_array is valid before plotting
            if segment_array.ndim == 2 and segment_array.shape[0] > 0 and segment_array.shape[1] == 3:
                if len(segment_array) > 1:
                    fig.add_trace(go.Scatter3d(
                        x=segment_array[:, 0], y=segment_array[:, 1], z=segment_array[:, 2],
                        mode='lines', line=dict(color=fiber_color, width=2),
                        name=filename if is_first_segment else None,
                        legendgroup=filename, showlegend=is_first_segment
                    ))
                elif len(segment_array) == 1: # Single point segment
                        fig.add_trace(go.Scatter3d(
                        x=segment_array[:, 0], y=segment_array[:, 1], z=segment_array[:, 2],
                        mode='markers', marker=dict(size=3, color=fiber_color),
                        name=filename if is_first_segment else None,
                        legendgroup=filename, showlegend=is_first_segment
                    ))
            else:
                    print(f"Warning: Invalid segment data for {filename}, segment {seg_idx+1}. Skipping segment plot.")


        # Plot individual direction vector
        mean_pt = properties['mean_point']
        dir_vec = properties['direction_vector']
        fiber_points_array = np.array(properties['all_points'])

        # Calculate scale based on this fiber's points range
        if fiber_points_array.size > 0:
                fiber_range = np.ptp(fiber_points_array, axis=0) # Peak-to-peak range
                valid_fiber_range = fiber_range[fiber_range > 1e-6]
                scale = np.linalg.norm(valid_fiber_range) * 0.4 if valid_fiber_range.size > 0 else 10
        else:
                scale = 10 # Default scale if no points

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
        aligned_vectors = align_vectors(all_individual_vectors) # Use imported function
        overall_direction = np.zeros(3)
        mean_vector = np.mean(aligned_vectors, axis=0) if aligned_vectors else np.zeros(3)

        # Determine overall direction (Mean or PCA fallback)
        if np.linalg.norm(mean_vector) > 1e-6:
                overall_direction = mean_vector / np.linalg.norm(mean_vector)
        elif aligned_vectors: # Fallback to PCA if mean is zero but vectors exist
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

        # Plot overall direction if found
        if np.linalg.norm(overall_direction) > 1e-6:
            overall_mean_point = np.mean(np.array(all_points_combined), axis=0)
            combined_range = np.ptp(np.array(all_points_combined), axis=0)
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
        title=f"Visualización de {processed_fibers_count} Fibras Nerviosas Procesadas",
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
