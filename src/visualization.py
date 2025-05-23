import numpy as np
import plotly.graph_objects as go
import plotly.colors as pcolors
from plotly.subplots import make_subplots
from analysis import calculate_vector_angles, calculate_robust_overall_direction 

# --- Helper function to adjust color brightness (no changes) ---
def adjust_color_brightness(hex_color, factor):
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
        else: return '#CCCCCC' 

# --- Function to generate sphere points (no changes) ---
def create_sphere_surface(radius, resolution=50):
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones(np.size(u)), np.cos(v))
    return x, y, z

# --- Function vector_to_polar_coords ---
def vector_to_polar_coords(vector_input):
    if vector_input is None:
        return None, None
    
    vector = np.array(vector_input) # Ensure it's a numpy array
    if vector.shape != (3,): 
        print(f"Warning: vector_to_polar_coords received an invalid shape: {vector.shape}")
        return None, None
        
    # Ensure the vector points to the northern hemisphere (Z >= 0)
    if vector[2] < 0: 
        vector = -vector 
        
    x, y, z = vector
    norm_xyz = np.linalg.norm(vector)
    if norm_xyz < 1e-9: return 0, 0 
    
    inclination_theta_rad = np.arccos(np.clip(z / norm_xyz, -1.0, 1.0)) 
    r_polar = np.sin(inclination_theta_rad)
    norm_xy = np.linalg.norm([x, y])
    if norm_xy < 1e-9: azimuth_phi_rad = 0.0
    else: azimuth_phi_rad = np.arctan2(y, x)
    azimuth_phi_deg = np.degrees(azimuth_phi_rad)
    if azimuth_phi_deg < 0: azimuth_phi_deg += 360
    return r_polar, azimuth_phi_deg

def create_empty_figure(title="No hay datos para mostrar", height=300):
    fig = go.Figure()
    fig.update_layout(
        title_text=title,
        title_font_color='white', 
        paper_bgcolor='rgba(30,30,30,1)', 
        plot_bgcolor='rgba(255,255,255,1)', 
        font=dict(color="white"), 
        xaxis=dict(showgrid=False, zeroline=False, visible=False, color='black'), 
        yaxis=dict(showgrid=False, zeroline=False, visible=False, color='black'), 
        height=height
    )
    if 'scene' in fig.layout:
        fig.update_layout(scene_bgcolor='rgba(255,255,255,1)')
    if 'polar' in fig.layout:
        fig.update_layout(polar_bgcolor='rgba(240,240,240,1)')
    return fig

def plot_fibers_for_layout(fiber_data_list):
    """
    Generates three separate Plotly figures for the new layout, overall direction text,
    and legend data (filename, color).
    Returns a dictionary: {'main_3d': fig_main, 'sphere': fig_sphere, 'polar': fig_polar, 
                           'results_text': overall_vector_info_text, 'legend_data': legend_items_data}
    """
    dark_paper_color = 'rgba(30,30,30,1)' 
    light_plot_color = 'rgba(255,255,255,1)' 
    light_polar_plot_color = 'rgba(240,240,240,1)'
    font_color_on_dark_paper = 'white'
    font_color_on_light_plot = 'black'

    results = {
        'main_3d': create_empty_figure("Visualización Espacial de Fibras", height=500),
        'sphere': create_empty_figure("Esfera de Dirección"),
        'polar': create_empty_figure("Mapa Polar de Direcciones"),
        'results_text': "Vector Director Promedio: No calculado",
        'legend_data': [],
        'export_data': {"Fibras Individuales": [], "Resumen General": {}} 
    }
    results['main_3d'].update_layout(paper_bgcolor=dark_paper_color, title_font_color=font_color_on_dark_paper, scene_bgcolor=light_plot_color)
    results['sphere'].update_layout(paper_bgcolor=dark_paper_color, title_font_color=font_color_on_dark_paper, scene_bgcolor=light_plot_color)
    results['polar'].update_layout(paper_bgcolor=dark_paper_color, title_font_color=font_color_on_dark_paper, polar_bgcolor=light_polar_plot_color)

    if not fiber_data_list:
        print("No fiber data to plot.")
        return results

    fig_main = go.Figure()
    fig_sphere = go.Figure()
    fig_polar = go.Figure()

    fiber_colors_plotly = pcolors.qualitative.Plotly 
    all_individual_props_for_calc = [] 
    processed_fibers_count = 0
    legend_items_data = [] 
    export_individual_fibers_list = []
    
    fig_main_trace_indices = {'fiber': [], 'individual_vector': [], 'overall_vector': -1}
    fig_main_current_trace_idx = 0

    for i, fiber_data_item in enumerate(fiber_data_list):
        properties = fiber_data_item.get('properties')
        segments = fiber_data_item.get('segments')
        filename = fiber_data_item.get('filename', f'Fibra {i+1}')
        if not properties or not segments or 'mean_point' not in properties or \
           'direction_vector' not in properties or 'all_points' not in properties:
            continue
        processed_fibers_count += 1
        
        current_fiber_color = fiber_colors_plotly[i % len(fiber_colors_plotly)]
        legend_items_data.append({'filename': filename, 'color': current_fiber_color})

        dir_vec_np = np.array(properties['direction_vector']) # Ensure NumPy array for calculations
        if dir_vec_np.shape != (3,): # Check shape after conversion
            print(f"Warning: Fiber '{filename}' has invalid direction_vector shape: {dir_vec_np.shape}")
            continue


        current_fiber_props = {
            'filename': filename,
            'direction_vector': dir_vec_np, # Store as NumPy array
            'mean_point': np.array(properties['mean_point']),
            'all_points': np.array(properties['all_points']),
            'base_color': current_fiber_color,
            'display_color': adjust_color_brightness(current_fiber_color, 0.7)
        }
        all_individual_props_for_calc.append(current_fiber_props)

        indiv_angles = calculate_vector_angles(dir_vec_np) # Pass NumPy array
        indiv_r_polar, indiv_theta_polar = vector_to_polar_coords(dir_vec_np) # Pass NumPy array
        
        export_individual_fibers_list.append({
            "Nombre del Archivo Original": filename,
            "Vector Director X": dir_vec_np[0] if dir_vec_np is not None else None,
            "Vector Director Y": dir_vec_np[1] if dir_vec_np is not None else None,
            "Vector Director Z": dir_vec_np[2] if dir_vec_np is not None else None,
            "Ángulo X (grados)": indiv_angles['x'] if indiv_angles else None,
            "Ángulo Y (grados)": indiv_angles['y'] if indiv_angles else None,
            "Ángulo Z (grados)": indiv_angles['z'] if indiv_angles else None,
            "Coordenada Polar r": indiv_r_polar,
            "Coordenada Polar θ (grados)": indiv_theta_polar
        })

        for seg_idx, segment in enumerate(segments):
            segment_array = np.array(segment)
            if segment_array.ndim == 2 and segment_array.shape[0] > 0 and segment_array.shape[1] == 3:
                trace_data = {'x': segment_array[:, 0], 'y': segment_array[:, 1], 'z': segment_array[:, 2],
                              'name': filename, 'legendgroup': filename, 
                              'showlegend': False, 
                              'visible': True, 'hoverinfo': 'name'}
                if len(segment_array) > 1:
                    fig_main.add_trace(go.Scatter3d(**trace_data, mode='lines', line=dict(color=current_fiber_color, width=2)))
                elif len(segment_array) == 1:
                    fig_main.add_trace(go.Scatter3d(**trace_data, mode='markers', marker=dict(size=3, color=current_fiber_color)))
                fig_main_trace_indices['fiber'].append(fig_main_current_trace_idx)
                fig_main_current_trace_idx += 1
        
    for vec_props in all_individual_props_for_calc:
        mean_pt = vec_props['mean_point']; dir_vec_np = vec_props['direction_vector']; color = vec_props['display_color']
        fiber_points_array = vec_props['all_points']; scale = 10 
        if fiber_points_array.size > 0: 
            fiber_range = np.ptp(fiber_points_array, axis=0)
            valid_fiber_range = fiber_range[fiber_range > 1e-6] 
            scale = np.linalg.norm(valid_fiber_range) * 0.4 if valid_fiber_range.size > 0 else 10
        p1 = mean_pt - dir_vec_np * scale; p2 = mean_pt + dir_vec_np * scale
        fig_main.add_trace(go.Scatter3d(
            x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]], 
            mode='lines', line=dict(color=color, width=4), 
            name=f"Vector {vec_props['filename']}", visible=False, showlegend=False, hoverinfo='name'
        ))
        fig_main_trace_indices['individual_vector'].append(fig_main_current_trace_idx)
        fig_main_current_trace_idx +=1

    overall_direction = None # This will be a NumPy array if calculated
    overall_vector_info_text = "Vector Director Promedio: No calculado"
    overall_vector_present_in_main = False
    overall_vector_text_for_dropdown = "<b>Dirección General Promedio</b><br>No determinada"
    export_overall_summary_dict = {}
    
    all_points_combined_np = np.array([pt for props in all_individual_props_for_calc for pt_list in props['all_points'] for pt in pt_list])
    if all_points_combined_np.ndim == 1 and all_points_combined_np.size > 0 : # Reshape if it became flat
        all_points_combined_np = all_points_combined_np.reshape(-1,3)


    if processed_fibers_count > 0 and all_points_combined_np.size > 0 :
        individual_vectors_for_overall_calc = [vp['direction_vector'] for vp in all_individual_props_for_calc if vp.get('direction_vector') is not None]
        if individual_vectors_for_overall_calc:
            overall_direction = calculate_robust_overall_direction(individual_vectors_for_overall_calc) 
        
        if overall_direction is not None and np.linalg.norm(overall_direction) > 1e-6:
            overall_direction = np.array(overall_direction) # Ensure it's a NumPy array
            overall_vector_present_in_main = True
            angles = calculate_vector_angles(overall_direction) # Pass NumPy array
            vec_str = f"[{overall_direction[0]:.3f}, {overall_direction[1]:.3f}, {overall_direction[2]:.3f}]"
            ang_str = f"X={angles['x']:.1f}°, Y={angles['y']:.1f}°, Z={angles['z']:.1f}°" if angles else "Error en ángulos"
            overall_vector_info_text = f"Vector: {vec_str}\nÁngulos: {ang_str}"
            overall_vector_text_for_dropdown = f"<b>Dirección General Promedio</b><br>Vector: {vec_str}<br>Ángulos: {ang_str.replace('°', '&deg;')}"

            overall_r_polar, overall_theta_polar = vector_to_polar_coords(overall_direction) # Pass NumPy array
            export_overall_summary_dict = {
                "Vector de Dirección General Promedio X": overall_direction[0],
                "Vector de Dirección General Promedio Y": overall_direction[1],
                "Vector de Dirección General Promedio Z": overall_direction[2],
                "Ángulo X (grados)": angles['x'] if angles else None,
                "Ángulo Y (grados)": angles['y'] if angles else None,
                "Ángulo Z (grados)": angles['z'] if angles else None,
                "Coordenada Polar r": overall_r_polar,
                "Coordenada Polar θ (grados)": overall_theta_polar
            }

            overall_mean_point = np.mean(all_points_combined_np, axis=0) if all_points_combined_np.size > 0 else np.array([0,0,0])
            combined_range = np.ptp(all_points_combined_np, axis=0) if all_points_combined_np.size > 0 else np.array([1,1,1])
            overall_scale = np.linalg.norm(combined_range[combined_range > 1e-6]) * 0.5 if np.any(combined_range > 1e-6) else 10
            p1_overall = overall_mean_point - overall_direction * overall_scale
            p2_overall = overall_mean_point + overall_direction * overall_scale
            fig_main.add_trace(go.Scatter3d(
                x=[p1_overall[0], p2_overall[0]], y=[p1_overall[1], p2_overall[1]], z=[p1_overall[2], p2_overall[2]],
                mode='lines', line=dict(color='black', width=8), 
                name='Dirección General Promedio', visible=False, showlegend=False, hoverinfo='name'
            ))
            fig_main_trace_indices['overall_vector'] = fig_main_current_trace_idx
            fig_main_current_trace_idx += 1
    
    results['results_text'] = overall_vector_info_text
    # Convert NumPy arrays in export_data to lists for JSON serialization
    export_data_final = {
        "Fibras Individuales": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in item.items()} for item in export_individual_fibers_list],
        "Resumen General": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in export_overall_summary_dict.items()}
    }
    results['export_data'] = export_data_final


    # --- Dropdown menu setup for fig_main (as before) ---
    num_fig_main_traces = fig_main_current_trace_idx
    vis_template_s1 = [False] * num_fig_main_traces
    for idx in fig_main_trace_indices['fiber']: 
        if idx < num_fig_main_traces: vis_template_s1[idx] = True
    vis_base_s1 = list(vis_template_s1) 
    vis_overall_only_s1 = list(vis_template_s1)
    if overall_vector_present_in_main and fig_main_trace_indices['overall_vector'] != -1 and fig_main_trace_indices['overall_vector'] < num_fig_main_traces:
        vis_overall_only_s1[fig_main_trace_indices['overall_vector']] = True
    vis_individual_only_s1 = list(vis_template_s1)
    for idx in fig_main_trace_indices['individual_vector']:
        if idx < num_fig_main_traces: vis_individual_only_s1[idx] = True
    vis_all_vectors_s1 = list(vis_template_s1)
    if overall_vector_present_in_main and fig_main_trace_indices['overall_vector'] != -1 and fig_main_trace_indices['overall_vector'] < num_fig_main_traces:
        vis_all_vectors_s1[fig_main_trace_indices['overall_vector']] = True
    for idx in fig_main_trace_indices['individual_vector']:
        if idx < num_fig_main_traces: vis_all_vectors_s1[idx] = True
    main_fig_update_buttons = [
        dict(label="Solo Fibras", method="update", args=[{"visible": vis_base_s1}, {"annotations[0].text": ""}]),
        dict(label="Fibras + Dir. General", method="update", args=[{"visible": vis_overall_only_s1}, {"annotations[0].text": overall_vector_text_for_dropdown if overall_vector_present_in_main else "No determinada"}]),
        dict(label="Fibras + Vectores Indiv.", method="update", args=[{"visible": vis_individual_only_s1}, {"annotations[0].text": ""}]),
        dict(label="Mostrar Todo", method="update", args=[{"visible": vis_all_vectors_s1}, {"annotations[0].text": overall_vector_text_for_dropdown if overall_vector_present_in_main else "No determinada"}])
    ]

    # --- Populate fig_sphere (as before) ---
    sphere_radius = 1.0
    sphere_x, sphere_y, sphere_z = create_sphere_surface(sphere_radius)
    fig_sphere.add_trace(go.Surface(
        x=sphere_x, y=sphere_y, z=sphere_z, opacity=0.3,
        colorscale=[[0, 'rgb(200,200,255)'], [1, 'rgb(200,200,255)']],
        showscale=False, name="Esfera Ref.", hoverinfo='skip'
    ))
    if overall_vector_present_in_main and overall_direction is not None: 
        arrow_dir1 = np.array(overall_direction)
        arrow_dir2 = -arrow_dir1
        arrow_color = 'black'; arrow_shaft_width = 7; arrow_head_size_ref = 0.25
        for adir, name_suffix in [(arrow_dir1, " (N)"), (arrow_dir2, " (S)")]:
            ep = adir * sphere_radius
            fig_sphere.add_trace(go.Scatter3d(x=[0, ep[0]], y=[0, ep[1]], z=[0, ep[2]], mode='lines', line=dict(color=arrow_color, width=arrow_shaft_width), showlegend=False, hoverinfo='skip'))
            fig_sphere.add_trace(go.Cone(x=[ep[0]], y=[ep[1]], z=[ep[2]], u=[adir[0]], v=[adir[1]], w=[adir[2]], colorscale=[[0, arrow_color], [1, arrow_color]], sizeref=arrow_head_size_ref, anchor="tip", showscale=False, name=f"Dir. Gen.{name_suffix}", hoverinfo="name"))

    # --- Populate fig_polar (as before) ---
    polar_r_indiv_data, polar_theta_indiv_data, polar_colors_indiv_data, polar_hover_indiv_data = [], [], [], [] 
    for vec_props in all_individual_props_for_calc: 
        r_pol, theta_deg_pol = vector_to_polar_coords(vec_props['direction_vector']) # Pass NumPy array
        if r_pol is not None: 
            polar_r_indiv_data.append(r_pol); polar_theta_indiv_data.append(theta_deg_pol)
            polar_colors_indiv_data.append(vec_props['base_color'])
            polar_hover_indiv_data.append(f"{vec_props['filename']}<br>r: {r_pol:.2f}, θ: {theta_deg_pol:.1f}°")
    if polar_r_indiv_data:
        fig_polar.add_trace(go.Scatterpolar(r=polar_r_indiv_data, theta=polar_theta_indiv_data, mode='markers', marker=dict(color=polar_colors_indiv_data, size=8, line=dict(color='black', width=0.5)), hovertext=polar_hover_indiv_data, hoverinfo="text", name="Fibras Individuales"))
    if overall_vector_present_in_main and overall_direction is not None: 
        r_overall, theta_overall_deg = vector_to_polar_coords(overall_direction) # Pass NumPy array
        if r_overall is not None:
            fig_polar.add_trace(go.Scatterpolar(r=[r_overall], theta=[theta_overall_deg], mode='markers', marker=dict(color='black', size=12, symbol='star', line=dict(color='darkgrey', width=1)), name="Dir. General Promedio"))


    # --- Layout Updates (as before) ---
    common_layout_args_fig_main = dict(
        paper_bgcolor=dark_paper_color,
        plot_bgcolor=light_plot_color, 
        font=dict(color=font_color_on_dark_paper), 
        title_font_color=font_color_on_dark_paper,
    )
    common_layout_args_others = dict(
        paper_bgcolor=dark_paper_color,
        font=dict(color=font_color_on_dark_paper),
        title_font_color=font_color_on_dark_paper,
    )
    fig_main.update_layout(
        title="Visualización Espacial de Fibras",
        scene=dict(
            xaxis_title='X', yaxis_title='Y', zaxis_title='Z', 
            aspectmode='data', bgcolor=light_plot_color, 
            xaxis=dict(title_font_color=font_color_on_light_plot, tickfont_color=font_color_on_light_plot, gridcolor='lightgrey', zerolinecolor='grey'),
            yaxis=dict(title_font_color=font_color_on_light_plot, tickfont_color=font_color_on_light_plot, gridcolor='lightgrey', zerolinecolor='grey'),
            zaxis=dict(title_font_color=font_color_on_light_plot, tickfont_color=font_color_on_light_plot, gridcolor='lightgrey', zerolinecolor='grey'),
            camera=dict(up=dict(x=0, y=1, z=0))
        ),
        margin=dict(l=10, r=10, b=10, t=70), showlegend=False, 
        updatemenus=[dict(
            buttons=main_fig_update_buttons, direction="down",
            pad={"r": 10, "t": 10}, showactive=True, active=0,
            x=0.05, xanchor="left", y=0.95, yanchor="top", 
            bgcolor="rgba(50,50,50,0.8)", bordercolor=font_color_on_dark_paper, font=dict(color=font_color_on_dark_paper) 
        )],
        annotations=[dict( 
            text="", name="info_annotation_main", align='left',
            showarrow=False, xref='paper', yref='paper',
            x=0.5, y=0.98, xanchor='center', yanchor='top', 
            font=dict(size=12, color=font_color_on_dark_paper), 
            bgcolor='rgba(50, 50, 50, 0.7)', borderpad=2 
        )],
        **common_layout_args_fig_main
    )
    fig_sphere.update_layout(
        title="Esfera de Dirección General",
        scene=dict(
            xaxis_title='X Dir', yaxis_title='Y Dir', zaxis_title='Z Dir', 
            aspectmode='cube', bgcolor=light_plot_color, 
            xaxis=dict(range=[-1.2, 1.2], title_font_color=font_color_on_light_plot, tickfont_color=font_color_on_light_plot, gridcolor='lightgrey', zerolinecolor='grey'), 
            yaxis=dict(range=[-1.2, 1.2], title_font_color=font_color_on_light_plot, tickfont_color=font_color_on_light_plot, gridcolor='lightgrey', zerolinecolor='grey'), 
            zaxis=dict(range=[-1.2, 1.2], title_font_color=font_color_on_light_plot, tickfont_color=font_color_on_light_plot, gridcolor='lightgrey', zerolinecolor='grey')
        ),
        margin=dict(l=10, r=10, b=10, t=40), showlegend=True, 
        legend=dict(bgcolor='rgba(50,50,50,0.8)', bordercolor=font_color_on_dark_paper, font_color=font_color_on_dark_paper, y=0.05, x=0.95, xanchor='right', yanchor='bottom'), 
        **common_layout_args_others
    )
    fig_polar.update_layout(
        title="Mapa Polar de Direcciones",
        polar=dict(
            bgcolor=light_polar_plot_color, 
            radialaxis=dict(visible=True, range=[0, 1], tickvals=[0, 0.5, 1], ticktext=['Vertical (Z+)', '45°', 'Horizontal'], linecolor=font_color_on_light_plot, gridcolor='darkgrey', tickfont_color=font_color_on_light_plot, tickangle=0 ),
            angularaxis=dict(visible=True, direction="clockwise", period=360, rotation=90, tickmode="array", tickvals=[0,45,90,135,180,225,270,315], ticktext=["0°(Y+)","45°","90°(X+)","135°","180°(Y-)","225°","270°(X-)","315°"], linecolor=font_color_on_light_plot, gridcolor='darkgrey', tickfont_color=font_color_on_dark_paper )
        ),
        margin=dict(l=10, r=10, b=10, t=40), showlegend=True, 
        legend=dict(bgcolor='rgba(50,50,50,0.8)', bordercolor=font_color_on_dark_paper, font_color=font_color_on_dark_paper, y=0.05, x=0.95, xanchor='right', yanchor='bottom'),
        **common_layout_args_others
    )
    
    results['main_3d'] = fig_main
    results['sphere'] = fig_sphere
    results['polar'] = fig_polar
    
    return results
