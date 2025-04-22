import numpy as np
import plotly.graph_objects as go
import plotly.colors as pcolors
from sklearn.decomposition import PCA # Needed for PCA fallback
# Import from sibling module analysis
from analysis import align_vectors, calculate_vector_angles

# --- Helper function to adjust color brightness ---
def adjust_color_brightness(hex_color, factor):
    """
    Adjusts the brightness of a hex color string.
    Handles potential errors during conversion.
    """
    try:
        hex_color_clean = hex_color.lstrip('#')
        if len(hex_color_clean) != 6:
             raise ValueError(f"Invalid hex color format: '{hex_color}'")
        rgb = tuple(int(hex_color_clean[i:i+2], 16) for i in (0, 2, 4))
        new_rgb = tuple(min(255, max(0, int(c * factor))) for c in rgb)
        return f"#{new_rgb[0]:02x}{new_rgb[1]:02x}{new_rgb[2]:02x}"
    except Exception as e:
        print(f"Warning: Could not adjust color '{hex_color}'. Using original. Error: {e}")
        if isinstance(hex_color, str) and hex_color.startswith('#') and len(hex_color) == 7:
             return hex_color
        else: return '#CCCCCC' # Fallback


def plot_multiple_fibers(fiber_data_list):
    """
    Creates an interactive 3D plot with a dropdown menu to control
    the visibility of the overall average vector and individual fiber vectors.

    Args:
        fiber_data_list (list): List of fiber data dictionaries.
    """
    if not fiber_data_list:
        print("No fiber data to plot.")
        return

    fig = go.Figure()
    fiber_colors = pcolors.qualitative.Plotly

    all_individual_vectors_props = [] # Store properties needed for plotting vectors
    all_points_combined = []
    processed_fibers_count = 0
    fiber_trace_indices = [] # Keep track of fiber trace indices

    # --- Pass 1: Add Fiber Traces and Prepare Vector Data ---
    current_trace_index = 0
    for i, fiber_data in enumerate(fiber_data_list):
        properties = fiber_data.get('properties')
        segments = fiber_data.get('segments')
        filename = fiber_data.get('filename', f'Fibra {i+1}')

        if not properties or not segments or 'mean_point' not in properties or \
           'direction_vector' not in properties or 'all_points' not in properties:
            print(f"Skipping fiber '{filename}' due to missing essential data for plotting.")
            continue # Skip this fiber entirely

        fiber_color = fiber_colors[i % len(fiber_colors)]
        processed_fibers_count += 1
        fiber_added_to_legend = False

        # Plot fiber segments (always visible initially)
        for seg_idx, segment in enumerate(segments):
            segment_array = np.array(segment)
            show_legend_for_segment = not fiber_added_to_legend

            if segment_array.ndim == 2 and segment_array.shape[0] > 0 and segment_array.shape[1] == 3:
                if len(segment_array) > 1:
                    fig.add_trace(go.Scatter3d(
                        x=segment_array[:, 0], y=segment_array[:, 1], z=segment_array[:, 2],
                        mode='lines', line=dict(color=fiber_color, width=2),
                        name=filename if show_legend_for_segment else None,
                        legendgroup=filename, showlegend=show_legend_for_segment,
                        visible=True # Fibers always visible
                    ))
                    fiber_trace_indices.append(current_trace_index)
                    current_trace_index += 1
                    if show_legend_for_segment: fiber_added_to_legend = True
                elif len(segment_array) == 1:
                     fig.add_trace(go.Scatter3d(
                        x=segment_array[:, 0], y=segment_array[:, 1], z=segment_array[:, 2],
                        mode='markers', marker=dict(size=3, color=fiber_color),
                        name=filename if show_legend_for_segment else None,
                        legendgroup=filename, showlegend=show_legend_for_segment,
                        visible=True # Fibers always visible
                    ))
                     fiber_trace_indices.append(current_trace_index)
                     current_trace_index += 1
                     if show_legend_for_segment: fiber_added_to_legend = True

        # Store properties needed later for vector plotting
        all_individual_vectors_props.append({
            'vector': properties['direction_vector'],
            'mean_point': properties['mean_point'],
            'all_points': properties['all_points'],
            'color': adjust_color_brightness(fiber_color, 0.7), # Darker shade
            'filename': filename
        })
        all_points_combined.extend(properties['all_points'])

    num_fiber_traces = current_trace_index # Total number of fiber traces added

    # --- Pass 2: Add Individual Vector Traces (Initially Invisible) ---
    individual_vector_trace_indices = []
    for i, vec_props in enumerate(all_individual_vectors_props):
        mean_pt = vec_props['mean_point']
        dir_vec = vec_props['vector']
        color = vec_props['color']
        fiber_points_array = np.array(vec_props['all_points'])

        if fiber_points_array.size > 0:
             fiber_range = np.ptp(fiber_points_array, axis=0)
             valid_fiber_range = fiber_range[fiber_range > 1e-6]
             scale = np.linalg.norm(valid_fiber_range) * 0.4 if valid_fiber_range.size > 0 else 10
        else: scale = 10

        p1 = mean_pt - dir_vec * scale
        p2 = mean_pt + dir_vec * scale
        fig.add_trace(go.Scatter3d(
            x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]],
            mode='lines', line=dict(color=color, width=4),
            name=f"Vector {vec_props['filename']}",
            visible=False, # Initially hidden
            showlegend=False
        ))
        individual_vector_trace_indices.append(current_trace_index)
        current_trace_index += 1

    num_individual_vector_traces = len(individual_vector_trace_indices)

    # --- Pass 3: Calculate and Add Overall Vector Trace (Initially Invisible) ---
    overall_vector_text = "<b>Dirección General Promedio</b><br>No determinada"
    overall_direction = None
    overall_vector_trace_index = -1 # Sentinel value
    overall_vector_present = False

    if processed_fibers_count > 0 and all_points_combined:
        individual_vectors = [vp['vector'] for vp in all_individual_vectors_props]
        aligned_vectors = align_vectors(individual_vectors)
        mean_vector = np.mean(aligned_vectors, axis=0) if aligned_vectors else np.zeros(3)

        if np.linalg.norm(mean_vector) > 1e-6:
             overall_direction = mean_vector / np.linalg.norm(mean_vector)
        elif aligned_vectors:
             print("Warning: Mean direction vector is close to zero. Using PCA on vectors instead.")
             try:
                 pca_vectors = PCA(n_components=1)
                 pca_vectors.fit(np.array(aligned_vectors))
                 overall_direction = pca_vectors.components_[0]
                 if aligned_vectors and np.dot(overall_direction, aligned_vectors[0]) < 0:
                     overall_direction = -overall_direction
             except Exception as pca_err: print(f"Error during PCA fallback: {pca_err}")

        # If overall direction was determined, calculate angles and add trace
        if overall_direction is not None and np.linalg.norm(overall_direction) > 1e-6:
            angles = calculate_vector_angles(overall_direction)
            if angles:
                 overall_vector_text = (f"<b>Dirección General Promedio</b><br>"
                                       f"Vector: [{overall_direction[0]:.3f}, {overall_direction[1]:.3f}, {overall_direction[2]:.3f}]<br>"
                                       f"Ángulos (°): X={angles['x']:.1f}, Y={angles['y']:.1f}, Z={angles['z']:.1f}")
            else:
                 overall_vector_text = (f"<b>Dirección General Promedio</b><br>"
                                       f"Vector: [{overall_direction[0]:.3f}, {overall_direction[1]:.3f}, {overall_direction[2]:.3f}]<br>"
                                       f"Ángulos (°): Error")

            overall_mean_point = np.mean(np.array(all_points_combined), axis=0)
            combined_range = np.ptp(np.array(all_points_combined), axis=0)
            valid_combined_range = combined_range[combined_range > 1e-6]
            overall_scale = np.linalg.norm(valid_combined_range) * 0.5 if valid_combined_range.size > 0 else 20
            p1_overall = overall_mean_point - overall_direction * overall_scale
            p2_overall = overall_mean_point + overall_direction * overall_scale

            fig.add_trace(go.Scatter3d(
                x=[p1_overall[0], p2_overall[0]], y=[p1_overall[1], p2_overall[1]], z=[p1_overall[2], p2_overall[2]],
                mode='lines', line=dict(color='black', width=8),
                name='Dirección General Promedio',
                visible=False, # Initially hidden
                showlegend=False
            ))
            overall_vector_trace_index = current_trace_index
            current_trace_index += 1
            overall_vector_present = True
        else:
             print("Skipping plot of overall direction vector as it could not be determined.")


    # --- Create Visibility Lists for Dropdown ---
    # State 0: Base (Fibers only)
    vis_base = [True] * num_fiber_traces + [False] * num_individual_vector_traces + ([False] if overall_vector_present else [])
    # State 1: Overall Only (Fibers + Overall)
    vis_overall_only = [True] * num_fiber_traces + [False] * num_individual_vector_traces + ([True] if overall_vector_present else [])
    # State 2: Individual Only (Fibers + Individuals)
    vis_individual_only = [True] * num_fiber_traces + [True] * num_individual_vector_traces + ([False] if overall_vector_present else [])
    # State 3: All Vectors (Fibers + Overall + Individuals)
    vis_all_vectors = [True] * num_fiber_traces + [True] * num_individual_vector_traces + ([True] if overall_vector_present else [])


    # --- Create Dropdown Menu Buttons ---
    dropdown_buttons = [
        dict(label="Ocultar Vectores",
             method="update",
             args=[{"visible": vis_base}, {"annotations[0].text": ""}]), # Clear annotation
        dict(label="Mostrar Dir. General",
             method="update",
             args=[{"visible": vis_overall_only}, {"annotations[0].text": overall_vector_text}]), # Show overall text
        dict(label="Mostrar Vectores Indiv.",
             method="update",
             args=[{"visible": vis_individual_only}, {"annotations[0].text": ""}]), # Clear annotation
        dict(label="Mostrar Todos los Vectores",
             method="update",
             args=[{"visible": vis_all_vectors}, {"annotations[0].text": overall_vector_text}]) # Show overall text when all are visible
    ]

    # --- Configure Layout ---
    fig.update_layout(
        title=f"Visualización de {processed_fibers_count} Fibras Nerviosas Procesadas",
        scene=dict(
            xaxis_title='X Coordenada', yaxis_title='Y Coordenada', zaxis_title='Z Coordenada',
            aspectmode='data', camera=dict(up=dict(x=0, y=1, z=0))
        ),
        margin=dict(l=10, r=10, b=10, t=80), # Adjusted top margin for dropdown
        legend=dict(
            title="Fibras:",
            yanchor="top", y=0.99, # Position legend top-left
            xanchor="left", x=0.01,
            traceorder='normal'
        ),
        # Add the dropdown menu
        updatemenus=[
            dict(
                buttons=dropdown_buttons,
                direction="down",
                pad={"r": 10, "t": 10},
                showactive=True, # Highlight the active choice
                active=0, # Default to "Ocultar Vectores"
                x=0.5, # Position dropdown center
                xanchor="center",
                y=1.12, # Position dropdown above plot
                yanchor="bottom"
            )
        ],
        # Add annotation area (initially empty)
        annotations=[
            dict(
                text="", # Initially empty
                align='left',
                showarrow=False,
                xref='paper', yref='paper',
                x=0.98, # <<< MOVED SLIGHTLY LEFT
                y=0.8, # Position to the right, vertically centered
                bordercolor='black', borderwidth=1, borderpad=4,
                bgcolor='rgba(255, 255, 255, 0.8)',
                font=dict( # <<< ADDED FONT SIZE
                    size=14 # Adjust size as needed
                )
            )
        ]
    )

    fig.show()
