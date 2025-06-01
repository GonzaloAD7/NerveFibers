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

# --- Function vector_to_polar_coords (no changes) ---
# This function returns r_polar and azimuth_phi_deg (standard mathematical angle)
def vector_to_polar_coords(vector_input):
    if vector_input is None:
        return None, None

    vector = np.array(vector_input)
    if vector.shape != (3,):
        print(f"Warning: vector_to_polar_coords received an invalid shape: {vector.shape}")
        return None, None

    # Ensure the vector points to the upper hemisphere (z >= 0) for polar plot consistency
    if vector[2] < 0:
        vector = -vector

    x, y, z = vector
    norm_xyz = np.linalg.norm(vector)
    if norm_xyz < 1e-9: return 0, 0

    inclination_theta_rad = np.arccos(np.clip(z / norm_xyz, -1.0, 1.0))
    r_polar = np.sin(inclination_theta_rad)
    norm_xy = np.linalg.norm([x, y])
    if norm_xy < 1e-9: # If vector is along Z-axis
        azimuth_phi_rad = 0.0 # Azimuth is undefined, can be set to 0
    else:
        azimuth_phi_rad = np.arctan2(y, x)
    
    azimuth_phi_deg = np.degrees(azimuth_phi_rad)
    if azimuth_phi_deg < 0: # Ensure angle is in [0, 360)
        azimuth_phi_deg += 360
        
    return r_polar, azimuth_phi_deg # azimuth_phi_deg is the standard angle (phi_standard)

def create_empty_figure(title="No data to display", height=300):
    fig = go.Figure()
    fig.update_layout(
        title_text=title,
        title_font_color='white',
        paper_bgcolor='rgba(30,30,30,1)',
        plot_bgcolor='rgba(255,255,255,1)', # Default light for plot area
        font=dict(color="white"), # Default font color for text on dark paper
        xaxis=dict(showgrid=False, zeroline=False, visible=False, color='black'),
        yaxis=dict(showgrid=False, zeroline=False, visible=False, color='black'),
        height=height
    )
    # Specific background for 3D scenes if the figure has one
    if 'scene' in fig.layout:
        fig.update_layout(scene_bgcolor='rgba(255,255,255,1)') # Light background for 3D scene
    # Specific background for polar plots if the figure has one
    if 'polar' in fig.layout:
        fig.update_layout(polar_bgcolor='rgba(240,240,240,1)') # Slightly off-white for polar plot area
    return fig

def plot_fibers_for_layout(fiber_data_list):
    # Define colors
    dark_paper_color = 'rgba(30,30,30,1)' # Dark background for the whole figure area
    light_plot_color = 'rgba(255,255,255,1)' # White background for 3D plot area
    light_polar_plot_color = 'rgba(240,240,240,1)' # Off-white for polar plot area
    font_color_on_dark_paper = 'white' # For titles, legends on dark paper
    font_color_on_light_plot = 'black' # For axis labels, ticks on light plot backgrounds

    # Initialize empty figures with appropriate styling
    results = {
        'main_3d': create_empty_figure("Spatial Fiber Visualization", height=500),
        'sphere': create_empty_figure("Overall Direction Sphere"),
        'polar': create_empty_figure("Polar Direction Map"),
        'results_text': "Average Direction Vector: Not calculated",
        'legend_data': [], 
        'export_data': {"Individual Fibers": [], "Overall Summary": {}}
    }
    # Apply specific background colors after creation if needed (create_empty_figure handles some)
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

    # For managing trace visibility in main_3d plot via dropdown
    fig_main_trace_indices = {'fiber': [], 'individual_vector': [], 'overall_vector': -1}
    fig_main_current_trace_idx = 0

    for i, fiber_data_item in enumerate(fiber_data_list):
        properties = fiber_data_item.get('properties')
        segments = fiber_data_item.get('segments')
        filename = fiber_data_item.get('filename', f'Fiber {i+1}')
        if not properties or not segments or 'mean_point' not in properties or \
           'direction_vector' not in properties or 'all_points' not in properties:
            continue
        processed_fibers_count += 1

        current_fiber_color = fiber_colors_plotly[i % len(fiber_colors_plotly)]
        legend_items_data.append({'filename': filename, 'color': current_fiber_color})

        dir_vec_np = np.array(properties['direction_vector'])
        if dir_vec_np.shape != (3,):
            print(f"Warning: Fiber '{filename}' has invalid direction_vector shape: {dir_vec_np.shape}")
            continue
        
        # Ensure direction vector points to upper hemisphere (z>=0) for consistent polar plot
        if dir_vec_np[2] < 0:
            dir_vec_np = -dir_vec_np

        current_fiber_props = {
            'filename': filename,
            'direction_vector': dir_vec_np, # Already oriented towards z>=0
            'mean_point': np.array(properties['mean_point']),
            'all_points': np.array(properties['all_points']),
            'base_color': current_fiber_color,
            'display_color': adjust_color_brightness(current_fiber_color, 0.7) # For vector lines
        }
        all_individual_props_for_calc.append(current_fiber_props)

        # Calculate angles and polar coords for EXPORT (using standard math angles)
        indiv_angles = calculate_vector_angles(dir_vec_np) # Angles with X,Y,Z axes
        indiv_r_polar, indiv_phi_standard_deg = vector_to_polar_coords(dir_vec_np) # indiv_phi_standard_deg is standard azimuth

        export_individual_fibers_list.append({
            "Original Filename": filename,
            "Direction Vector X": dir_vec_np[0] if dir_vec_np is not None else None,
            "Direction Vector Y": dir_vec_np[1] if dir_vec_np is not None else None,
            "Direction Vector Z": dir_vec_np[2] if dir_vec_np is not None else None,
            "Angle X (degrees)": indiv_angles['x'] if indiv_angles else None,
            "Angle Y (degrees)": indiv_angles['y'] if indiv_angles else None,
            "Angle Z (degrees)": indiv_angles['z'] if indiv_angles else None,
            "Polar Coordinate r": indiv_r_polar, # This 'r' is sin(inclination)
            "Polar Coordinate θ (degrees)": indiv_phi_standard_deg # This is standard azimuth for export
        })

        # Plot fiber segments in main 3D plot
        for seg_idx, segment in enumerate(segments):
            segment_array = np.array(segment)
            if segment_array.ndim == 2 and segment_array.shape[0] > 0 and segment_array.shape[1] == 3:
                trace_data = {'x': segment_array[:, 0], 'y': segment_array[:, 1], 'z': segment_array[:, 2],
                              'name': filename, 'legendgroup': filename,
                              'showlegend': False, # Individual segments not in legend
                              'visible': True, 'hoverinfo': 'name'}
                if len(segment_array) > 1: # Line segment
                    fig_main.add_trace(go.Scatter3d(**trace_data, mode='lines', line=dict(color=current_fiber_color, width=2)))
                elif len(segment_array) == 1: # Single point (unlikely for segment, but robust)
                    fig_main.add_trace(go.Scatter3d(**trace_data, mode='markers', marker=dict(size=3, color=current_fiber_color)))
                fig_main_trace_indices['fiber'].append(fig_main_current_trace_idx)
                fig_main_current_trace_idx += 1
    
    # Plot individual direction vectors in main 3D plot (initially hidden)
    for vec_props in all_individual_props_for_calc:
        mean_pt = vec_props['mean_point']; dir_vec_np = vec_props['direction_vector']; color = vec_props['display_color']
        fiber_points_array = vec_props['all_points']; scale = 10 # Default scale
        if fiber_points_array.size > 0:
            fiber_range = np.ptp(fiber_points_array, axis=0) # Peak-to-peak range for X, Y, Z
            valid_fiber_range = fiber_range[fiber_range > 1e-6] # Consider only non-zero ranges
            scale = np.linalg.norm(valid_fiber_range) * 0.4 if valid_fiber_range.size > 0 else 10
        
        p1 = mean_pt - dir_vec_np * scale 
        p2 = mean_pt + dir_vec_np * scale
        fig_main.add_trace(go.Scatter3d(
            x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]],
            mode='lines', line=dict(color=color, width=4),
            name=f"Vector {vec_props['filename']}", visible=False, showlegend=False, hoverinfo='name'
        ))
        fig_main_trace_indices['individual_vector'].append(fig_main_current_trace_idx)
        fig_main_current_trace_idx +=1

    # Calculate and plot overall average direction
    overall_direction = None
    overall_vector_info_text = "Average Direction Vector: Not calculated"
    overall_vector_present_in_main = False
    overall_vector_text_for_dropdown = "<b>Average Overall Direction</b><br>Not determined"
    export_overall_summary_dict = {}

    # Combine all points from all fibers for calculating overall mean point
    all_points_combined_list = []
    for props in all_individual_props_for_calc:
        if props['all_points'].size > 0:
            all_points_combined_list.extend(props['all_points'].tolist()) # Use tolist() to handle potential nested lists/arrays
    
    all_points_combined_np = np.array(all_points_combined_list) if all_points_combined_list else np.array([])


    if processed_fibers_count > 0 and all_points_combined_np.size > 0 :
        # Ensure all_points_combined_np is 2D
        if all_points_combined_np.ndim == 1 and all_points_combined_np.size % 3 == 0:
             all_points_combined_np = all_points_combined_np.reshape(-1,3)
        elif all_points_combined_np.ndim != 2 or all_points_combined_np.shape[1] != 3:
            print(f"Warning: all_points_combined_np has unexpected shape: {all_points_combined_np.shape}. Skipping overall direction display.")
            all_points_combined_np = np.array([]) # Prevent further errors

        individual_vectors_for_overall_calc = [vp['direction_vector'] for vp in all_individual_props_for_calc if vp.get('direction_vector') is not None]
        if individual_vectors_for_overall_calc:
            overall_direction_calc = calculate_robust_overall_direction(individual_vectors_for_overall_calc)
            if overall_direction_calc is not None and np.linalg.norm(overall_direction_calc) > 1e-6:
                overall_direction = np.array(overall_direction_calc)
                # Ensure overall_direction points to upper hemisphere (z>=0)
                if overall_direction[2] < 0:
                    overall_direction = -overall_direction
                
                overall_vector_present_in_main = True
                angles = calculate_vector_angles(overall_direction) # For export and display text
                vec_str = f"[{overall_direction[0]:.3f}, {overall_direction[1]:.3f}, {overall_direction[2]:.3f}]"
                ang_str = f"X={angles['x']:.1f}°, Y={angles['y']:.1f}°, Z={angles['z']:.1f}°" if angles else "Angle calculation error"
                overall_vector_info_text = f"Vector: {vec_str}\nAngles: {ang_str}" # For results card
                overall_vector_text_for_dropdown = f"<b>Average Overall Direction</b><br>Vector: {vec_str}<br>Angles: {ang_str.replace('°', '&deg;')}" # For dropdown info

                # Polar coords for EXPORT (using standard math angles)
                overall_r_polar, overall_phi_standard_deg = vector_to_polar_coords(overall_direction)

                export_overall_summary_dict = {
                    "Average Direction Vector X": overall_direction[0],
                    "Average Direction Vector Y": overall_direction[1],
                    "Average Direction Vector Z": overall_direction[2],
                    "Angle X (degrees)": angles['x'] if angles else None,
                    "Angle Y (degrees)": angles['y'] if angles else None,
                    "Angle Z (degrees)": angles['z'] if angles else None,
                    "Polar Coordinate r": overall_r_polar,
                    "Polar Coordinate θ (degrees)": overall_phi_standard_deg # Standard azimuth for export
                }

                # Plot overall direction vector in main 3D plot (initially hidden)
                if all_points_combined_np.size > 0 :
                    overall_mean_point = np.mean(all_points_combined_np, axis=0)
                    combined_range = np.ptp(all_points_combined_np, axis=0)
                    overall_scale = np.linalg.norm(combined_range[combined_range > 1e-6]) * 0.5 if np.any(combined_range > 1e-6) else 10
                    p1_overall = overall_mean_point - overall_direction * overall_scale
                    p2_overall = overall_mean_point + overall_direction * overall_scale
                    fig_main.add_trace(go.Scatter3d(
                        x=[p1_overall[0], p2_overall[0]], y=[p1_overall[1], p2_overall[1]], z=[p1_overall[2], p2_overall[2]],
                        mode='lines', line=dict(color='black', width=8),
                        name='Average Overall Direction', visible=False, showlegend=False, hoverinfo='name'
                    ))
                    fig_main_trace_indices['overall_vector'] = fig_main_current_trace_idx
                    fig_main_current_trace_idx += 1
                else: # Fallback if all_points_combined_np is empty but overall_direction was calculated (e.g. from single fiber)
                    # Plot centered at origin if no points available for mean
                    overall_scale = 10 
                    p1_overall = -overall_direction * overall_scale
                    p2_overall = overall_direction * overall_scale
                    fig_main.add_trace(go.Scatter3d(
                        x=[p1_overall[0], p2_overall[0]], y=[p1_overall[1], p2_overall[1]], z=[p1_overall[2], p2_overall[2]],
                        mode='lines', line=dict(color='black', width=8),
                        name='Average Overall Direction', visible=False, showlegend=False, hoverinfo='name'
                    ))
                    fig_main_trace_indices['overall_vector'] = fig_main_current_trace_idx
                    fig_main_current_trace_idx += 1


    results['results_text'] = overall_vector_info_text # For results card
    export_data_final = { # Ensure numpy types are converted for JSON compatibility if needed later
        "Individual Fibers": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in item.items()} for item in export_individual_fibers_list],
        "Overall Summary": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in export_overall_summary_dict.items()}
    }
    results['export_data'] = export_data_final

    # --- Visibility settings for main_3d plot dropdown ---
    num_fig_main_traces = fig_main_current_trace_idx 
    vis_template_s1 = [False] * num_fig_main_traces # Start with all traces hidden
    # Make fiber segment traces visible by default
    for idx in fig_main_trace_indices['fiber']:
        if idx < num_fig_main_traces: vis_template_s1[idx] = True 
    
    vis_base_s1 = list(vis_template_s1) # Only fibers visible

    vis_overall_only_s1 = list(vis_template_s1) # Fibers + Overall Vector
    if overall_vector_present_in_main and fig_main_trace_indices['overall_vector'] != -1 and fig_main_trace_indices['overall_vector'] < num_fig_main_traces:
        vis_overall_only_s1[fig_main_trace_indices['overall_vector']] = True

    vis_individual_only_s1 = list(vis_template_s1) # Fibers + Individual Vectors
    for idx in fig_main_trace_indices['individual_vector']:
        if idx < num_fig_main_traces: vis_individual_only_s1[idx] = True
    
    vis_all_vectors_s1 = list(vis_template_s1) # Fibers + Individual Vectors + Overall Vector
    if overall_vector_present_in_main and fig_main_trace_indices['overall_vector'] != -1 and fig_main_trace_indices['overall_vector'] < num_fig_main_traces:
        vis_all_vectors_s1[fig_main_trace_indices['overall_vector']] = True
    for idx in fig_main_trace_indices['individual_vector']:
        if idx < num_fig_main_traces: vis_all_vectors_s1[idx] = True

    main_fig_update_buttons = [
        dict(label="Fibers Only", method="update", args=[{"visible": vis_base_s1}, {"annotations[0].text": ""}]),
        dict(label="Fibers + Avg. Direction", method="update", args=[{"visible": vis_overall_only_s1}, {"annotations[0].text": overall_vector_text_for_dropdown if overall_vector_present_in_main else "Not determined"}]),
        dict(label="Fibers + Indiv. Vectors", method="update", args=[{"visible": vis_individual_only_s1}, {"annotations[0].text": ""}]),
        dict(label="Show All Vectors", method="update", args=[{"visible": vis_all_vectors_s1}, {"annotations[0].text": overall_vector_text_for_dropdown if overall_vector_present_in_main else "Not determined"}])
    ]

    # --- Sphere Plot ---
    sphere_radius = 1.0
    sphere_x, sphere_y, sphere_z = create_sphere_surface(sphere_radius)
    fig_sphere.add_trace(go.Surface(
        x=sphere_x, y=sphere_y, z=sphere_z, opacity=0.3,
        colorscale=[[0, 'rgb(200,200,255)'], [1, 'rgb(200,200,255)']], # Light blue sphere
        showscale=False, name="Reference Sphere", hoverinfo='skip'
    ))
    if overall_vector_present_in_main and overall_direction is not None:
        arrow_dir1 = np.array(overall_direction)
        arrow_dir2 = -arrow_dir1
        arrow_color = 'black'; arrow_shaft_width = 7; arrow_head_size_ref = 0.25
        for adir, name_suffix in [(arrow_dir1, " (N)"), (arrow_dir2, " (S)")]:
            ep = adir * sphere_radius
            fig_sphere.add_trace(go.Scatter3d(x=[0, ep[0]], y=[0, ep[1]], z=[0, ep[2]], mode='lines', line=dict(color=arrow_color, width=arrow_shaft_width), showlegend=False, hoverinfo='skip'))
            fig_sphere.add_trace(go.Cone(x=[ep[0]], y=[ep[1]], z=[ep[2]], u=[adir[0]], v=[adir[1]], w=[adir[2]], colorscale=[[0, arrow_color], [1, arrow_color]], sizeref=arrow_head_size_ref, anchor="tip", showscale=False, name=f"Avg. Dir.{name_suffix}", hoverinfo="name"))


    # --- Polar Plot ---
    polar_r_indiv_data, polar_theta_visual_indiv_data, polar_colors_indiv_data, polar_hover_indiv_data = [], [], [], []
    for vec_props in all_individual_props_for_calc:
        # vec_props['direction_vector'] is already oriented with z>=0
        r_pol, phi_standard_deg = vector_to_polar_coords(vec_props['direction_vector'])
        if r_pol is not None:
            # Transform standard azimuth (phi_standard_deg) to visual theta for polar plot
            theta_visual_deg = (90 - phi_standard_deg + 360) % 360
            
            polar_r_indiv_data.append(r_pol)
            polar_theta_visual_indiv_data.append(theta_visual_deg) # Use visual angle
            polar_colors_indiv_data.append(vec_props['base_color'])
            polar_hover_indiv_data.append(f"{vec_props['filename']}<br>r: {r_pol:.2f}, θ: {theta_visual_deg:.1f}°") # Show visual angle in hover

    if polar_r_indiv_data:
        fig_polar.add_trace(go.Scatterpolar(
            r=polar_r_indiv_data, 
            theta=polar_theta_visual_indiv_data, # Use transformed visual theta
            mode='markers', 
            marker=dict(color=polar_colors_indiv_data, size=8, line=dict(color='black', width=0.5)), 
            hovertext=polar_hover_indiv_data, 
            hoverinfo="text", 
            name="Individual Fibers"
        ))

    if overall_vector_present_in_main and overall_direction is not None:
        # overall_direction is already oriented with z>=0
        r_overall, overall_phi_standard_deg = vector_to_polar_coords(overall_direction)
        if r_overall is not None:
            # Transform standard azimuth to visual theta for polar plot
            overall_theta_visual_deg = (90 - overall_phi_standard_deg + 360) % 360
            
            fig_polar.add_trace(go.Scatterpolar(
                r=[r_overall], 
                theta=[overall_theta_visual_deg], # Use transformed visual theta
                mode='markers', 
                marker=dict(color='black', size=12, symbol='star', line=dict(color='darkgrey', width=1)), 
                name="Average Overall Direction",
                hovertext=f"Average Overall<br>r: {r_overall:.2f}, θ: {overall_theta_visual_deg:.1f}°", # Show visual angle
                hoverinfo="text"
            ))

    # --- Layout Updates for all figures ---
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
        title="Spatial Fiber Visualization",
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
            bgcolor="rgba(90,90,90,0.3)", bordercolor='black', font=dict(color='black')
        )],
        annotations=[dict( # Annotation for displaying overall vector info from dropdown
            text="", name="info_annotation_main", align='left',
            showarrow=False, xref='paper', yref='paper',
            x=0.5, y=0.98, xanchor='center', yanchor='top', # Position at top-center
            font=dict(size=12, color=font_color_on_dark_paper),
            bgcolor='rgba(50, 50, 50, 0.7)', borderpad=2
        )],
        hoverlabel=dict(
            namelength=-1
        ),
        **common_layout_args_fig_main
    )

    fig_sphere.update_layout(
        title="Overall Direction Sphere",
        scene=dict(
            xaxis_title='X Dir', yaxis_title='Y Dir', zaxis_title='Z Dir',
            aspectmode='cube', bgcolor=light_plot_color,
            xaxis=dict(range=[-1.2, 1.2], title_font_color=font_color_on_light_plot, tickfont_color=font_color_on_light_plot, gridcolor='lightgrey', zerolinecolor='grey'),
            yaxis=dict(range=[-1.2, 1.2], title_font_color=font_color_on_light_plot, tickfont_color=font_color_on_light_plot, gridcolor='lightgrey', zerolinecolor='grey'),
            zaxis=dict(range=[-1.2, 1.2], title_font_color=font_color_on_light_plot, tickfont_color=font_color_on_light_plot, gridcolor='lightgrey', zerolinecolor='grey')
        ),
        margin=dict(l=30, r=30, b=30, t=50, pad=5),
        showlegend=True,
        legend=dict(bgcolor='rgba(50,50,50,0.8)', bordercolor=font_color_on_dark_paper, font_color=font_color_on_dark_paper, y=0.05, x=0.95, xanchor='right', yanchor='bottom'),
        **common_layout_args_others
    )

    fig_polar.update_layout(
        title="Polar Direction Map",
        polar=dict(
            bgcolor=light_polar_plot_color, # Background of the polar plot area
            radialaxis=dict(
                visible=True, range=[0, 1], tickvals=[0, 0.5, 1], 
                ticktext=['Vertical (Z+)', '45°', 'Horizontal'], 
                linecolor=font_color_on_light_plot, gridcolor='darkgrey', 
                tickfont_color=font_color_on_light_plot, tickangle=0 
            ),
            angularaxis=dict(
                visible=True, direction="clockwise", period=360, rotation=90, # 0 at top, clockwise
                tickmode="array", 
                tickvals=[0, 45, 90, 135, 180, 225, 270, 315], 
                ticktext=["0° (Y+)", "45°", "90° (X+)", "135°", "180° (Y-)", "225°", "270° (X-)", "315°"], 
                linecolor=font_color_on_light_plot, gridcolor='darkgrey', 
                tickfont_color=font_color_on_dark_paper # Ticks on light background
            )
        ),
        margin=dict(l=45, r=45, b=45, t=60, pad=5),
        showlegend=True, # Show legend for individual vs average
        legend=dict(
            bgcolor='rgba(50,50,50,0.8)', # Semi-transparent dark legend background
            bordercolor=font_color_on_dark_paper,
            font_color=font_color_on_dark_paper, # Legend text color
            y=-0.2, x=0.5, # Position legend below plot, centered
            xanchor='center',
            yanchor='top',
            orientation='h', # Horizontal legend
            itemclick=False, # Disable toggling visibility by clicking legend items here
            itemdoubleclick=False
        ),
        **common_layout_args_others
    )

    results['main_3d'] = fig_main
    results['sphere'] = fig_sphere
    results['polar'] = fig_polar
    results['legend_data'] = legend_items_data 

    return results
