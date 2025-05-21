import numpy as np
import plotly.graph_objects as go
import plotly.colors as pcolors
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from analysis import calculate_vector_angles, calculate_robust_overall_direction

# --- Helper function to adjust color brightness ---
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

def vector_to_polar_coords(vector_input):
    """
    Converts a 3D vector to polar coordinates for the plot, ensuring it
    represents a direction in the northern hemisphere (Z >= 0).
    r = sin(inclination_theta_rad) -> 0 for vertical up, 1 for horizontal
    theta_polar = azimuth_phi_deg (0-360 range)
    """
    vector = np.array(vector_input) # Ensure it's a numpy array

    # Ensure the vector points to the northern hemisphere (Z >= 0)
    if vector[2] < 0:
        vector = -vector # Invert the vector

    x, y, z = vector
    norm_xyz = np.linalg.norm(vector)
    if norm_xyz < 1e-9: # Zero vector
        return 0, 0 # r=0, theta_polar=0

    # Inclination theta (angle with Z-axis, 0 to pi/2 for northern hemisphere)
    # Since we ensured z >= 0, arccos(z/norm_xyz) will be between 0 and pi/2.
    inclination_theta_rad = np.arccos(np.clip(z / norm_xyz, -1.0, 1.0)) # Clip for safety

    # Radius for polar plot: r = sin(inclination_theta)
    r_polar = np.sin(inclination_theta_rad)

    # Azimuth phi (angle in XY plane, -pi to pi)
    norm_xy = np.linalg.norm([x, y])
    if norm_xy < 1e-9: # Vector lies on Z axis (and Z >=0, so it's Z+)
        azimuth_phi_rad = 0.0
    else:
        azimuth_phi_rad = np.arctan2(y, x)

    azimuth_phi_deg = np.degrees(azimuth_phi_rad) # Convert to degrees

    # Adjust to 0-360 range
    if azimuth_phi_deg < 0:
        azimuth_phi_deg += 360

    return r_polar, azimuth_phi_deg


def plot_multiple_fibers(fiber_data_list):
    """
    Creates an interactive figure with three subplots.
    Polar plot now exclusively represents northern hemisphere directions.
    """
    if not fiber_data_list:
        print("No fiber data to plot.")
        return

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{'type': 'scene', 'rowspan': 2}, {'type': 'scene'}],
               [None,                             {'type': 'polar'}]],
        subplot_titles=("Visualización Espacial de Fibras", "Esfera de Dirección General", "Mapa Polar de Direcciones (Hemisferio Norte)"),
        vertical_spacing=0.1,
        horizontal_spacing=0.05
    )

    fiber_colors = pcolors.qualitative.Plotly
    all_individual_vectors_props = []
    all_points_combined = []
    processed_fibers_count = 0
    subplot1_trace_indices = {'fiber': [], 'individual_vector': [], 'overall_vector': -1}
    subplot1_current_trace_idx = 0

    # --- Pass 1: Prepare data and add Fiber Traces to Subplot 1 (scene1) ---
    for i, fiber_data in enumerate(fiber_data_list):
        properties = fiber_data.get('properties'); segments = fiber_data.get('segments')
        filename = fiber_data.get('filename', f'Fibra {i+1}')
        if not properties or not segments or 'mean_point' not in properties or \
           'direction_vector' not in properties or 'all_points' not in properties: continue
        processed_fibers_count += 1; fiber_color = fiber_colors[i % len(fiber_colors)]
        for seg_idx, segment in enumerate(segments):
            segment_array = np.array(segment); show_legend_for_segment = False
            if segment_array.ndim == 2 and segment_array.shape[0] > 0 and segment_array.shape[1] == 3:
                trace_data = {'x': segment_array[:, 0], 'y': segment_array[:, 1], 'z': segment_array[:, 2], 'name': filename, 'legendgroup': filename, 'showlegend': show_legend_for_segment, 'visible': True, 'hoverinfo': 'name'}
                if len(segment_array) > 1: fig.add_trace(go.Scatter3d(**trace_data, mode='lines', line=dict(color=fiber_color, width=2)), row=1, col=1)
                elif len(segment_array) == 1: fig.add_trace(go.Scatter3d(**trace_data, mode='markers', marker=dict(size=3, color=fiber_color)), row=1, col=1)
                subplot1_trace_indices['fiber'].append(subplot1_current_trace_idx); subplot1_current_trace_idx += 1
        all_individual_vectors_props.append({'vector': properties['direction_vector'], 'mean_point': properties['mean_point'], 'all_points': properties['all_points'], 'color': adjust_color_brightness(fiber_color, 0.7), 'base_color': fiber_color, 'filename': filename})
        all_points_combined.extend(properties['all_points']) # all_points_combined is a list of arrays' rows

    # --- Pass 2: Add Individual Vector Traces to Subplot 1 (scene1, Initially Invisible) ---
    for i, vec_props in enumerate(all_individual_vectors_props):
        mean_pt = vec_props['mean_point']; dir_vec = vec_props['vector']; color = vec_props['color']
        fiber_points_array = np.array(vec_props['all_points']); scale = 10
        if fiber_points_array.size > 0: fiber_range = np.ptp(fiber_points_array, axis=0); valid_fiber_range = fiber_range[fiber_range > 1e-6]; scale = np.linalg.norm(valid_fiber_range) * 0.4 if valid_fiber_range.size > 0 else 10
        p1 = mean_pt - dir_vec * scale; p2 = mean_pt + dir_vec * scale
        fig.add_trace(go.Scatter3d(x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]], mode='lines', line=dict(color=color, width=4), name=f"Vector {vec_props['filename']}", visible=False, showlegend=False, hoverinfo='name'), row=1, col=1)
        subplot1_trace_indices['individual_vector'].append(subplot1_current_trace_idx); subplot1_current_trace_idx += 1

    # --- Pass 3: Calculate Overall Vector (ROBUSTLY) and Add Trace to Subplot 1 (scene1, Initially Invisible) ---
    overall_vector_text = "<b>Dirección General Promedio</b><br>No determinada"; overall_direction = None; overall_vector_present = False
    if processed_fibers_count > 0 and all_points_combined:
        individual_vectors_for_overall_calc = [vp['vector'] for vp in all_individual_vectors_props if vp.get('vector') is not None]
        if individual_vectors_for_overall_calc: overall_direction = calculate_robust_overall_direction(individual_vectors_for_overall_calc)
        else: overall_direction = None

        if overall_direction is not None and np.linalg.norm(overall_direction) > 1e-6:
            angles = calculate_vector_angles(overall_direction)
            if angles: overall_vector_text = (f"<b>Dirección General Promedio</b><br>" f"Vector: [{overall_direction[0]:.3f}, {overall_direction[1]:.3f}, {overall_direction[2]:.3f}]<br>" f"Ángulos (°): X={angles['x']:.1f}, Y={angles['y']:.1f}, Z={angles['z']:.1f}")
            else: overall_vector_text = (f"<b>Dirección General Promedio</b><br>" f"Vector: [{overall_direction[0]:.3f}, {overall_direction[1]:.3f}, {overall_direction[2]:.3f}]<br>" f"Ángulos (°): Error")

            # --- MODIFIED SECTION FOR overall_scale CALCULATION ---
            overall_mean_point = np.array([0.0, 0.0, 0.0]) # Default
            overall_scale = 20.0 # Default
            combined_range = np.array([]) # Default empty array
            valid_combined_range = np.array([]) # Default empty array

            if all_points_combined: # This should be true if processed_fibers_count > 0
                try:
                    # Convert list of point lists/arrays into a single 2D NumPy array
                    # all_points_combined was extended with rows, so it's a list of lists (points)
                    stacked_points = np.array(all_points_combined) # Convert list of points to 2D array

                    if stacked_points.ndim == 2 and stacked_points.shape[0] > 0:
                        overall_mean_point = np.mean(stacked_points, axis=0) # Calculate mean from stacked points
                        if stacked_points.shape[0] == 1: # Only one point overall
                            combined_range = np.zeros(stacked_points.shape[1], dtype=float)
                        else:
                            combined_range = np.ptp(stacked_points, axis=0)
                        
                        # Now combined_range is defined.
                        valid_combined_range = combined_range[combined_range > 1e-6]
                        # valid_combined_range is now defined, possibly as an empty array.
                        
                        if valid_combined_range.size > 0:
                            overall_scale = np.linalg.norm(valid_combined_range) * 0.5
                        # else: overall_scale remains its default value (20.0)
                    else:
                        print("Warning: Stacked points for overall scale calculation is not a valid 2D array. Using default scale and mean.")
                except Exception as e: # Catch any error during stacking or ptp
                    print(f"Error processing points for overall scale: {e}. Using default scale and mean.")
            else:
                print("Warning: all_points_combined is empty when calculating overall_scale (should not happen if fibers were processed). Using default scale and mean.")
            # --- END OF MODIFIED SECTION ---

            p1_overall = overall_mean_point - overall_direction * overall_scale; p2_overall = overall_mean_point + overall_direction * overall_scale
            fig.add_trace(go.Scatter3d(x=[p1_overall[0], p2_overall[0]], y=[p1_overall[1], p2_overall[1]], z=[p1_overall[2], p2_overall[2]], mode='lines', line=dict(color='black', width=8), name='Dirección General Promedio', visible=False, showlegend=False, hoverinfo='name'), row=1, col=1)
            subplot1_trace_indices['overall_vector'] = subplot1_current_trace_idx; subplot1_current_trace_idx += 1; overall_vector_present = True
        else: print("Skipping overall direction vector."); overall_direction = None; overall_vector_present = False

    # --- Pass 4: Add Sphere and Arrow to Subplot 2 (scene2) ---
    # (No changes in this section)
    sphere_radius = 1.0
    sphere_x, sphere_y, sphere_z = create_sphere_surface(sphere_radius, resolution=30)
    fig.add_trace(go.Surface(x=sphere_x, y=sphere_y, z=sphere_z, opacity=0.4, colorscale=[[0, 'rgb(200,200,255)'], [1, 'rgb(200,200,255)']], showscale=False, name="Esfera Ref.", hoverinfo='skip', showlegend=False), row=1, col=2)
    if overall_vector_present:
        overall_dir_sphere = np.array(overall_direction);
        if overall_dir_sphere[2] < 0: overall_dir_sphere = -overall_dir_sphere
        arrow_color = 'black'; arrow_shaft_width = 5; arrow_head_size_ref = 0.20
        arrow_end_point = overall_dir_sphere * sphere_radius
        fig.add_trace(go.Scatter3d(x=[0, arrow_end_point[0]], y=[0, arrow_end_point[1]], z=[0, arrow_end_point[2]], mode='lines', line=dict(color=arrow_color, width=arrow_shaft_width), hoverinfo='skip', showlegend=False), row=1, col=2)
        fig.add_trace(go.Cone(x=[arrow_end_point[0]], y=[arrow_end_point[1]], z=[arrow_end_point[2]], u=[overall_dir_sphere[0]], v=[overall_dir_sphere[1]], w=[overall_dir_sphere[2]], colorscale=[[0, arrow_color], [1, arrow_color]], sizeref=arrow_head_size_ref, anchor="tip", showscale=False, name="Dir. Gen. Flecha", hoverinfo="name", showlegend=False), row=1, col=2)

    # --- Pass 5: Add Polar Plot to Subplot 3 (polar1) ---
    # (No changes in this section)
    polar_r_indiv, polar_theta_indiv, polar_colors_indiv, polar_hover_indiv = [], [], [], []
    for vec_props in all_individual_vectors_props:
        r, theta_deg = vector_to_polar_coords(vec_props['vector'])
        polar_r_indiv.append(r); polar_theta_indiv.append(theta_deg); polar_colors_indiv.append(vec_props['base_color'])
        polar_hover_indiv.append(f"{vec_props['filename']}<br>r (horizontalidad): {r:.2f}<br>θ (azimutal): {theta_deg:.1f}°")
    if polar_r_indiv:
        fig.add_trace(go.Scatterpolar(r=polar_r_indiv, theta=polar_theta_indiv, mode='markers', marker=dict(color=polar_colors_indiv, size=8, line=dict(color='black', width=0.5)), hovertext=polar_hover_indiv, hoverinfo="text", name="Fibras Individuales (Polar)", showlegend=False), row=2, col=2)
    if overall_vector_present:
        r_overall, theta_overall_deg = vector_to_polar_coords(overall_direction)
        hover_overall_polar = f"Dir. General Promedio<br>r (horizontalidad): {r_overall:.2f}<br>θ (azimutal): {theta_overall_deg:.1f}°"
        fig.add_trace(go.Scatterpolar(r=[r_overall], theta=[theta_overall_deg], mode='markers', marker=dict(color='black', size=12, symbol='star', line=dict(color='white', width=1)), hovertext=hover_overall_polar, hoverinfo="text", name="Dir. General (Polar)", showlegend=False), row=2, col=2)

    # --- Create Visibility Lists for Dropdown (Targeting ONLY Subplot 1 Traces) ---
    # (No changes in this section)
    num_subplot1_traces = subplot1_current_trace_idx
    vis_template_s1 = [False] * num_subplot1_traces
    for idx in subplot1_trace_indices['fiber']: vis_template_s1[idx] = True
    vis_base_s1 = list(vis_template_s1)
    vis_overall_only_s1 = list(vis_template_s1);
    if overall_vector_present and subplot1_trace_indices['overall_vector'] != -1 : vis_overall_only_s1[subplot1_trace_indices['overall_vector']] = True
    vis_individual_only_s1 = list(vis_template_s1);
    for idx in subplot1_trace_indices['individual_vector']: vis_individual_only_s1[idx] = True
    vis_all_vectors_s1 = list(vis_template_s1);
    if overall_vector_present and subplot1_trace_indices['overall_vector'] != -1 : vis_all_vectors_s1[subplot1_trace_indices['overall_vector']] = True
    for idx in subplot1_trace_indices['individual_vector']: vis_all_vectors_s1[idx] = True

    # --- Create Dropdown Menu Buttons (Using update method) ---
    # (No changes in this section)
    update_buttons = [
        dict(label="Ocultar Vectores (en Subplot Izdo.)", method="update", args=[{"visible": vis_base_s1}, {"annotations[0].text": ""}],),
        dict(label="Mostrar Dir. General (en Subplot Izdo.)", method="update", args=[{"visible": vis_overall_only_s1}, {"annotations[0].text": overall_vector_text if overall_vector_present else "No determinada"}],),
        dict(label="Mostrar Vectores Indiv. (en Subplot Izdo.)", method="update", args=[{"visible": vis_individual_only_s1}, {"annotations[0].text": ""}],),
        dict(label="Mostrar Todos los Vectores (en Subplot Izdo.)", method="update", args=[{"visible": vis_all_vectors_s1}, {"annotations[0].text": overall_vector_text if overall_vector_present else "No determinada"}],)
    ]

    # --- Configure Layout ---
    # (No changes in this section)
    fig.update_layout(
        title_text=f"Visualización de {processed_fibers_count} Fibras Nerviosas Procesadas",
        scene1=dict(domain=dict(x=[0.0, 0.5], y=[0.0, 1.0]), xaxis_title='X Espacial', yaxis_title='Y Espacial', zaxis_title='Z Espacial', aspectmode='data', camera=dict(up=dict(x=0, y=1, z=0))),
        scene2=dict(domain=dict(x=[0.55, 1.0], y=[0.5, 1.0]), xaxis_title='X Dir', yaxis_title='Y Dir', zaxis_title='Z Dir', aspectmode='cube',
                     xaxis=dict(range=[-1.2*sphere_radius, 1.2*sphere_radius], autorange=False, zeroline=True, showticklabels=True, title='X'),
                     yaxis=dict(range=[-1.2*sphere_radius, 1.2*sphere_radius], autorange=False, zeroline=True, showticklabels=True, title='Y'),
                     zaxis=dict(range=[-1.2*sphere_radius, 1.2*sphere_radius], autorange=False, zeroline=True, showticklabels=True, title='Z')),
        polar1=dict(domain=dict(x=[0.55, 1.0], y=[0.0, 0.45]),
                     radialaxis=dict(visible=True, range=[0, 1], tickvals=[0, 0.5, 1], ticktext=['Vertical (Z+)', '45° Inclinación', 'Horizontal']),
                     angularaxis=dict(visible=True, direction="clockwise", period=360, rotation=90, tickmode="array", tickvals=[0,45,90,135,180,225,270,315], ticktext=["0° (Y+)","45°","90° (X+)","135°","180° (Y-)","225°","270° (X-)","315°"])),
        margin=dict(l=10, r=10, b=10, t=100), showlegend=False,
        updatemenus=[dict(buttons=update_buttons, direction="down", pad={"r": 10, "t": 10}, showactive=True, active=0, x=0.25, xanchor="center", y=1.12, yanchor="bottom")],
        annotations=[dict(text="", name="info_annotation", align='left', showarrow=False, xref='paper', yref='paper', x=0.25, y=0.98, xanchor='center', yanchor='top', bordercolor='black', borderwidth=1, borderpad=4, bgcolor='rgba(255, 255, 255, 0.8)', font=dict(size=14))]
    )
    fig.show()
