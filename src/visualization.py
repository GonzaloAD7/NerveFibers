import numpy as np
import plotly.graph_objects as go
import plotly.colors as pcolors
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from analysis import align_vectors, calculate_vector_angles

# --- Helper function to adjust color brightness ---
# (Keep the adjust_color_brightness function as it was)
def adjust_color_brightness(hex_color, factor):
    """Adjusts the brightness of a hex color string."""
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

# --- Function to generate sphere points for Surface plot ---
def create_sphere_surface(radius, resolution=50):
    """Generates points for a sphere surface plot."""
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones(np.size(u)), np.cos(v))
    return x, y, z


def plot_multiple_fibers(fiber_data_list):
    """
    Creates an interactive figure with two 3D subplots:
    1. Left: Fibers and selectable vectors.
    2. Right: Smooth sphere with an arrow indicating the overall average direction.

    Args:
        fiber_data_list (list): List of fiber data dictionaries.
    """
    if not fiber_data_list:
        print("No fiber data to plot.")
        return

    # Create figure with 2 3D subplots
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scene'}, {'type': 'scene'}]], # Both are 3D scenes
        subplot_titles=("Visualización Espacial de Fibras", "Dirección General Promedio")
    )

    fiber_colors = pcolors.qualitative.Plotly
    all_individual_vectors_props = []
    all_points_combined = []
    processed_fibers_count = 0
    subplot1_trace_indices = {'fiber': [], 'individual_vector': [], 'overall_vector': -1}
    subplot1_current_trace_idx = 0

    # --- Pass 1: Prepare data and add Fiber Traces to Subplot 1 ---
    # (No changes in this section)
    for i, fiber_data in enumerate(fiber_data_list):
        properties = fiber_data.get('properties'); segments = fiber_data.get('segments')
        filename = fiber_data.get('filename', f'Fibra {i+1}')
        if not properties or not segments or 'mean_point' not in properties or \
           'direction_vector' not in properties or 'all_points' not in properties: continue
        processed_fibers_count += 1; fiber_color = fiber_colors[i % len(fiber_colors)]
        fiber_added_to_legend = False
        for seg_idx, segment in enumerate(segments):
            segment_array = np.array(segment); show_legend_for_segment = False
            if segment_array.ndim == 2 and segment_array.shape[0] > 0 and segment_array.shape[1] == 3:
                trace_data = {'x': segment_array[:, 0], 'y': segment_array[:, 1], 'z': segment_array[:, 2], 'name': filename, 'legendgroup': filename, 'showlegend': show_legend_for_segment, 'visible': True, 'hoverinfo': 'name'}
                if len(segment_array) > 1: fig.add_trace(go.Scatter3d(**trace_data, mode='lines', line=dict(color=fiber_color, width=2)), row=1, col=1)
                elif len(segment_array) == 1: fig.add_trace(go.Scatter3d(**trace_data, mode='markers', marker=dict(size=3, color=fiber_color)), row=1, col=1)
                subplot1_trace_indices['fiber'].append(subplot1_current_trace_idx); subplot1_current_trace_idx += 1
        all_individual_vectors_props.append({'vector': properties['direction_vector'], 'mean_point': properties['mean_point'], 'all_points': properties['all_points'], 'color': adjust_color_brightness(fiber_color, 0.7), 'filename': filename})
        all_points_combined.extend(properties['all_points'])
    num_fiber_traces = len(subplot1_trace_indices['fiber'])

    # --- Pass 2: Add Individual Vector Traces to Subplot 1 (Initially Invisible) ---
    # (No changes in this section)
    for i, vec_props in enumerate(all_individual_vectors_props):
        mean_pt = vec_props['mean_point']; dir_vec = vec_props['vector']; color = vec_props['color']
        fiber_points_array = np.array(vec_props['all_points']); scale = 10
        if fiber_points_array.size > 0: fiber_range = np.ptp(fiber_points_array, axis=0); valid_fiber_range = fiber_range[fiber_range > 1e-6]; scale = np.linalg.norm(valid_fiber_range) * 0.4 if valid_fiber_range.size > 0 else 10
        p1 = mean_pt - dir_vec * scale; p2 = mean_pt + dir_vec * scale
        fig.add_trace(go.Scatter3d(x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]], mode='lines', line=dict(color=color, width=4), name=f"Vector {vec_props['filename']}", visible=False, showlegend=False, hoverinfo='name'), row=1, col=1)
        subplot1_trace_indices['individual_vector'].append(subplot1_current_trace_idx); subplot1_current_trace_idx += 1
    num_individual_vector_traces = len(subplot1_trace_indices['individual_vector'])

    # --- Pass 3: Calculate Overall Vector and Add Trace to Subplot 1 (Initially Invisible) ---
    overall_vector_text = "<b>Dirección General Promedio</b><br>No determinada"; overall_direction = None; overall_vector_present = False
    if processed_fibers_count > 0 and all_points_combined:
        individual_vectors = [vp['vector'] for vp in all_individual_vectors_props]; aligned_vectors = align_vectors(individual_vectors); mean_vector = np.mean(aligned_vectors, axis=0) if aligned_vectors else np.zeros(3)
        if np.linalg.norm(mean_vector) > 1e-6: overall_direction = mean_vector / np.linalg.norm(mean_vector)
        elif aligned_vectors: # Check if aligned_vectors is not empty
             print("Warning: Mean direction vector is close to zero. Using PCA on vectors instead.")
             # --- MODIFIED TRY-EXCEPT BLOCK ---
             try:
                 # Ensure aligned_vectors is a numpy array for PCA and not empty
                 vectors_array = np.array(aligned_vectors)
                 if vectors_array.ndim != 2 or vectors_array.shape[1] != 3 or vectors_array.shape[0] == 0:
                      raise ValueError("Aligned vectors array is empty or has incorrect shape for PCA.")

                 pca_vectors = PCA(n_components=1)
                 pca_vectors.fit(vectors_array)
                 calculated_direction = pca_vectors.components_[0]

                 # Check dot product, aligned_vectors[0] exists because of outer 'elif aligned_vectors:'
                 if np.dot(calculated_direction, aligned_vectors[0]) < 0:
                     overall_direction = -calculated_direction
                 else:
                     overall_direction = calculated_direction

             except Exception as pca_err:
                 print(f"Error during PCA fallback: {pca_err}")
                 overall_direction = None # Ensure it's None if PCA fails
             # --- END OF MODIFIED BLOCK ---

        if overall_direction is not None and np.linalg.norm(overall_direction) > 1e-6:
            # (Rest of the plotting logic for overall vector remains the same)
            angles = calculate_vector_angles(overall_direction)
            if angles: overall_vector_text = (f"<b>Dirección General Promedio</b><br>" f"Vector: [{overall_direction[0]:.3f}, {overall_direction[1]:.3f}, {overall_direction[2]:.3f}]<br>" f"Ángulos (°): X={angles['x']:.1f}, Y={angles['y']:.1f}, Z={angles['z']:.1f}")
            else: overall_vector_text = (f"<b>Dirección General Promedio</b><br>" f"Vector: [{overall_direction[0]:.3f}, {overall_direction[1]:.3f}, {overall_direction[2]:.3f}]<br>" f"Ángulos (°): Error")
            overall_mean_point = np.mean(np.array(all_points_combined), axis=0); combined_range = np.ptp(np.array(all_points_combined), axis=0); valid_combined_range = combined_range[combined_range > 1e-6]; overall_scale = np.linalg.norm(valid_combined_range) * 0.5 if valid_combined_range.size > 0 else 20
            p1_overall = overall_mean_point - overall_direction * overall_scale; p2_overall = overall_mean_point + overall_direction * overall_scale
            fig.add_trace(go.Scatter3d(x=[p1_overall[0], p2_overall[0]], y=[p1_overall[1], p2_overall[1]], z=[p1_overall[2], p2_overall[2]], mode='lines', line=dict(color='black', width=8), name='Dirección General Promedio', visible=False, showlegend=False, hoverinfo='name'), row=1, col=1)
            subplot1_trace_indices['overall_vector'] = subplot1_current_trace_idx; subplot1_current_trace_idx += 1; overall_vector_present = True
        else:
            print("Skipping plot of overall direction vector as it could not be determined.")
            overall_direction = None # Ensure it's None if not determined
            overall_vector_present = False


    # --- Pass 4: Add Smooth Sphere and Average Direction Arrow to Subplot 2 ---
    # (No changes in this section)
    sphere_radius = 1.0
    sphere_x, sphere_y, sphere_z = create_sphere_surface(sphere_radius, resolution=50) # Use Surface points
    fig.add_trace(go.Surface(x=sphere_x, y=sphere_y, z=sphere_z, opacity=0.5, colorscale=[[0, 'rgb(173,216,230)'], [1, 'rgb(173,216,230)']], showscale=False, name="Esfera de Referencia", hoverinfo='skip', showlegend=False), row=1, col=2) # Add to subplot 2
    if overall_vector_present:
        arrow_color = 'black'; arrow_shaft_width = 5; arrow_head_size_ref = 0.15
        arrow_end_point = overall_direction * sphere_radius
        fig.add_trace(go.Scatter3d(x=[0, arrow_end_point[0]], y=[0, arrow_end_point[1]], z=[0, arrow_end_point[2]], mode='lines', line=dict(color=arrow_color, width=arrow_shaft_width), hoverinfo='skip', showlegend=False), row=1, col=2) # Add to subplot 2
        fig.add_trace(go.Cone(x=[arrow_end_point[0]], y=[arrow_end_point[1]], z=[arrow_end_point[2]], u=[overall_direction[0]], v=[overall_direction[1]], w=[overall_direction[2]], colorscale=[[0, arrow_color], [1, arrow_color]], sizeref=arrow_head_size_ref, anchor="tip", showscale=False, name="Dir. General Promedio (Flecha)", hovertext=overall_vector_text.replace('<br>', '\n'), hoverinfo="text", showlegend=False), row=1, col=2) # Add to subplot 2


    # --- Create Visibility Lists for Dropdown (Targeting ONLY Subplot 1 Traces) ---
    # (No changes needed here)
    num_subplot1_traces = subplot1_current_trace_idx
    vis_template_s1 = [False] * num_subplot1_traces
    for idx in subplot1_trace_indices['fiber']: vis_template_s1[idx] = True
    vis_base_s1 = list(vis_template_s1)
    vis_overall_only_s1 = list(vis_template_s1);
    if overall_vector_present: vis_overall_only_s1[subplot1_trace_indices['overall_vector']] = True
    vis_individual_only_s1 = list(vis_template_s1);
    for idx in subplot1_trace_indices['individual_vector']: vis_individual_only_s1[idx] = True
    vis_all_vectors_s1 = list(vis_template_s1);
    if overall_vector_present: vis_all_vectors_s1[subplot1_trace_indices['overall_vector']] = True
    for idx in subplot1_trace_indices['individual_vector']: vis_all_vectors_s1[idx] = True

    # --- Create Dropdown Menu Buttons (Using update method) ---
    # (No changes needed here)
    update_buttons = [
        dict(label="Ocultar Vectores (en Subplot Izdo.)", method="update", args=[{"visible": vis_base_s1}, {"annotations[0].text": ""}],),
        dict(label="Mostrar Dir. General (en Subplot Izdo.)", method="update", args=[{"visible": vis_overall_only_s1}, {"annotations[0].text": overall_vector_text}],),
        dict(label="Mostrar Vectores Indiv. (en Subplot Izdo.)", method="update", args=[{"visible": vis_individual_only_s1}, {"annotations[0].text": ""}],),
        dict(label="Mostrar Todos los Vectores (en Subplot Izdo.)", method="update", args=[{"visible": vis_all_vectors_s1}, {"annotations[0].text": overall_vector_text}],)
    ]

    # --- Configure Layout ---
    # (No changes needed here)
    fig.update_layout(
        title_text=f"Visualización de {processed_fibers_count} Fibras Nerviosas Procesadas",
        scene1=dict(domain=dict(x=[0.0, 0.5], y=[0.0, 1.0]), xaxis_title='X Espacial', yaxis_title='Y Espacial', zaxis_title='Z Espacial', aspectmode='data', camera=dict(up=dict(x=0, y=1, z=0))),
        scene2=dict(domain=dict(x=[0.5, 1.0], y=[0.0, 1.0]), xaxis_title='X Dirección', yaxis_title='Y Dirección', zaxis_title='Z Dirección', aspectmode='cube',
                     xaxis=dict(range=[-1.2*sphere_radius, 1.2*sphere_radius], autorange=False, zeroline=True, showticklabels=True, title='X Dirección'),
                     yaxis=dict(range=[-1.2*sphere_radius, 1.2*sphere_radius], autorange=False, zeroline=True, showticklabels=True, title='Y Dirección'),
                     zaxis=dict(range=[-1.2*sphere_radius, 1.2*sphere_radius], autorange=False, zeroline=True, showticklabels=True, title='Z Dirección')),
        margin=dict(l=10, r=10, b=10, t=100), showlegend=False, # Hide legend
        updatemenus=[dict(buttons=update_buttons, direction="down", pad={"r": 10, "t": 10}, showactive=True, active=0, x=0.5, xanchor="center", y=1.12, yanchor="bottom")],
        annotations=[dict(text="", name="info_annotation", align='left', showarrow=False, xref='paper', yref='paper', x=0.5, y=0.98, xanchor='center', yanchor='top', bordercolor='black', borderwidth=1, borderpad=4, bgcolor='rgba(255, 255, 255, 0.8)', font=dict(size=14))]
    )

    fig.show()
