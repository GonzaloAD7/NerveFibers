import dash # Asegúrate de que dash esté importado para usar dash.ctx
from dash import dcc, html, ALL, MATCH 
from dash.dependencies import Input, Output, State
import dash_bootstrap_components as dbc 
import base64
import io
import os
import tempfile
import plotly.graph_objects as go
import pandas as pd
import json
import numpy as np

# Imports for automatically opening the browser
import webbrowser
from threading import Timer

import file_parser
import analysis
import visualization

# Configuration
MAX_FILES = 1000
MAX_FILE_SIZE_MB = 5
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.FONT_AWESOME], 
    title="NerveFibers",
    suppress_callback_exceptions=True 
)
server = app.server

# --- Estilos ---
PAGE_BACKGROUND_COLOR = '#121212'
SIDEBAR_BACKGROUND_COLOR = '#1E1E1E'
TEXT_COLOR_LIGHT = '#FFFFFF'
TEXT_COLOR_MUTED = '#adb5bd'
LOADING_SPINNER_COLOR = '#007BFF'
TITLE_BORDER_COLOR = '#444'

sidebar_style = {
    "position": "fixed", "top": 0, "left": 0, "bottom": 0, "width": "20rem",
    "padding": "2rem 1rem", "background-color": SIDEBAR_BACKGROUND_COLOR,
    "color": TEXT_COLOR_LIGHT, "display": "flex", "flexDirection": "column",
}
content_style = {
    "margin-left": "22rem", "margin-right": "2rem", "padding": "2rem 1rem",
    "background-color": PAGE_BACKGROUND_COLOR, "min-height": "100vh",
    "color": TEXT_COLOR_LIGHT, "display": "flex", "flexDirection": "column"
}
fiber_legend_list_style = {
    'overflowY': 'auto', 'overflowX': 'auto', 'padding': '0.5rem',
    'border': f'1px solid {TEXT_COLOR_LIGHT}20', 'borderRadius': '5px',
    'maxHeight': 'calc(100vh - 33rem)' # Ajustado para dejar espacio a los nuevos botones
}
loading_component_style = {
    'flexGrow': 1, 'display': 'flex', 'flexDirection': 'column', 'position': 'relative'
}
main_title_style = {
    'color': TEXT_COLOR_LIGHT, 'textAlign': 'center', 'marginBottom': '1.5rem',
    'paddingBottom': '1rem', 'borderBottom': f'1px solid {TITLE_BORDER_COLOR}',
    'fontSize': '1.75rem'
}

# --- Layout de la Aplicación ---
app.layout = html.Div(style={'backgroundColor': PAGE_BACKGROUND_COLOR, 'minHeight': '100vh'}, children=[
    dcc.Store(id='export-data-store'),
    dcc.Store(id='visibility-store', data={}), 
    dcc.Download(id='download-csv'),
    dcc.Download(id='download-json'),
    html.Div( # Sidebar
        [
            html.H2("Nerve Fibers Direction Analyzer", className="display-6", style=main_title_style),
            dcc.Upload(
                id='upload-data',
                children=html.Div([
                    html.Div('Drag and Drop .wrl files here', style={'marginBottom': '5px'}),
                    html.Div('or', style={'marginBottom': '5px'}),
                    dbc.Button(
                        "Click to Select Files", id='upload-button-styled', className="sidebar-button",
                        style={'fontSize': '1rem', 'padding': '0.5rem 1rem', 'marginTop': '5px'}
                    )
                ]),
                multiple=True,
                style={
                    'width': '100%', 'height': '150px', 'lineHeight': 'normal',
                    'borderWidth': '2px', 'borderStyle': 'dashed', 'borderRadius': '5px',
                    'borderColor': TEXT_COLOR_MUTED, 'textAlign': 'center', 'padding': '20px 10px',
                    'marginBottom': '1rem', 'color': TEXT_COLOR_LIGHT,
                    'backgroundColor': SIDEBAR_BACKGROUND_COLOR, 'display': 'flex',
                    'flexDirection': 'column', 'alignItems': 'center',
                    'justifyContent': 'center', 'cursor': 'pointer'
                },
            ),
            dbc.DropdownMenu(
                label="Export Results",
                children=[
                    dbc.DropdownMenuItem("Export as CSV", id="export-csv-button", n_clicks=0),
                    dbc.DropdownMenuItem("Export as JSON", id="export-json-button", n_clicks=0),
                ],
                color="light", size="md", className="w-100 sidebar-button mt-2 mb-3",
                menu_variant="dark", group=True, toggle_class_name="dropdown-menu-button"
            ),
            html.Div(id='fiber-legend-section-wrapper', style={'display': 'none', 'margin-top': '1rem'}, children=[
                html.H5("Selected Fibres", id='fiber-legend-title', style={'color': TEXT_COLOR_LIGHT, 'marginTop': '0rem', 'marginBottom':'0.5rem', 'textAlign':'center'}),
                html.Div(id='fiber-legend-list', style=fiber_legend_list_style), 
                html.Div([
                    dbc.Button("Select All", id="select-all-btn", color="secondary", size="sm", className="select-buttons", style={"padding":" 0.3rem 2rem", "margin-top": "0.8rem", "margin-right": "0.5rem"}, disabled=True),
                    dbc.Button("Unselect All", id="deselect-all-btn", color="secondary", size="sm", className="select-buttons", style={"margin-right": "0.25rem !important", "padding":" 0.3rem 2rem", "margin-top": "0.8rem"}, disabled=True),
                ], className="mb-2 text-center"), # text-center para centrar los botones
            ]),
        ],
        style=sidebar_style,
    ),
    html.Div(id="page-content", style=content_style, children=[ # El resto del layout no cambia
        dcc.Loading(
            id="loading-content-spinner", type="default", color=LOADING_SPINNER_COLOR,
            style=loading_component_style, parent_style={'flexGrow': 1, 'display':'flex'},
            children=[
                dbc.Row(style={'width':'100%', 'flexGrow':1}, children=[
                    dbc.Col(md=9, children=[
                        html.Div(id='main-3d-plot-wrapper', children=[
                            dbc.Row(dbc.Col(dcc.Graph(id='main-3d-plot', style={'height': '60vh'})))
                        ]),
                        html.Div(id='secondary-plots-wrapper', children=[
                            dbc.Row([
                                dbc.Col(dcc.Graph(id='sphere-plot', style={'height': '38vh'}), md=6),
                                dbc.Col(dcc.Graph(id='polar-plot', style={'height': '38vh'}), md=6),
                            ], className="mt-3")
                        ])
                    ]),
                    html.Div(id='numerical-results-section-wrapper', className="col-md-3", children=[
                        html.H4("Numerical Results", style={'color': TEXT_COLOR_LIGHT, 'marginTop':'0rem', 'marginBottom':'1rem'}),
                        html.Div(id='results-output-area', className="results-card-container")
                    ])
                ])
            ]
        ),
        dbc.Row(dbc.Col(html.Div(id='message-area', className="my-3"), width=12))
    ])
])

# --- create_results_card (sin cambios) ---
def create_results_card(summary_data):
    if not summary_data or not isinstance(summary_data, dict) or not any(summary_data.values()):
        return None
    def format_value(value, precision=3, suffix=""):
        if value is None: return "N/A"
        try: return f"{float(value):.{precision}f}{suffix}"
        except (ValueError, TypeError): return str(value)
    vx = summary_data.get("Average Direction Vector X")
    vy = summary_data.get("Average Direction Vector Y")
    vz = summary_data.get("Average Direction Vector Z")
    vector_str = f"[{format_value(vx)}, {format_value(vy)}, {format_value(vz)}]" if all(v is not None for v in [vx,vy,vz]) else "N/A"
    card_content = [
        dbc.CardHeader("Average Direction Vector", className="results-card-header"),
        dbc.CardBody([
            dbc.Row([dbc.Col("Vector:", width="auto", className="results-label"), dbc.Col(vector_str, className="results-value")], className="mb-3 align-items-center"),
            html.H6("Angles with Cartesian Axes:", className="card-subtitle"),
            dbc.Row([dbc.Col("X-Axis:", width="auto", className="results-label"), dbc.Col(format_value(summary_data.get("Angle X (degrees)"), precision=1, suffix="°"), className="results-value")], className="mb-1 align-items-center"),
            dbc.Row([dbc.Col("Y-Axis:", width="auto", className="results-label"), dbc.Col(format_value(summary_data.get("Angle Y (degrees)"), precision=1, suffix="°"), className="results-value")], className="mb-1 align-items-center"),
            dbc.Row([dbc.Col("Z-Axis:", width="auto", className="results-label"), dbc.Col(format_value(summary_data.get("Angle Z (degrees)"), precision=1, suffix="°"), className="results-value")], className="mb-3 align-items-center"),
            html.H6("Polar Coordinates:", className="card-subtitle"),
            dbc.Row([dbc.Col("r (horizontality):", width="auto", className="results-label"), dbc.Col(format_value(summary_data.get("Polar Coordinate r"), precision=2), className="results-value")], className="mb-1 align-items-center"),
            dbc.Row([dbc.Col("θ (azimuthal):", width="auto", className="results-label"), dbc.Col(format_value(summary_data.get("Polar Coordinate θ (degrees)"), precision=1, suffix="°"), className="results-value")], className="align-items-center"),
        ], className="results-card-body")]
    return dbc.Card(card_content, className="mb-3 results-card")

# --- Callback Principal para Cargar Datos y Generar Leyenda ---
@app.callback(
    [Output('main-3d-plot', 'figure'),
     Output('sphere-plot', 'figure'),
     Output('polar-plot', 'figure'),
     Output('results-output-area', 'children'),
     Output('message-area', 'children'),
     Output('main-3d-plot-wrapper', 'style'),
     Output('secondary-plots-wrapper', 'style'),
     Output('fiber-legend-section-wrapper', 'style'),
     Output('fiber-legend-list', 'children'),
     Output('export-data-store', 'data'),
     Output('numerical-results-section-wrapper', 'style'),
     Output('visibility-store', 'data'),
     Output('select-all-btn', 'disabled'), # NUEVO: Output para habilitar/deshabilitar botón
     Output('deselect-all-btn', 'disabled') # NUEVO: Output para habilitar/deshabilitar botón
     ],
    [Input('upload-data', 'contents')],
    [State('upload-data', 'filename')]
)
def update_graphs_and_results(list_of_contents, list_of_names):
    # print("DEBUG: update_graphs_and_results - INICIO") 
    initial_graph_wrapper_style = {'display': 'none'}
    visible_graph_wrapper_style = {'display': 'block'}
    hidden_legend_section_style = {'display': 'none'}
    visible_legend_section_style = {
        'display': 'flex', 'flexDirection': 'column', 'flexGrow': 1,
        'minHeight': '100px', 'marginTop': '2rem', 'marginBottom': '1rem'
    }
    hidden_numerical_results_style = {'display': 'none'}
    visible_numerical_results_style = {'display': 'block', 'height': '100%'}

    empty_main_fig = visualization.create_empty_figure("Spatial Fiber Visualization", height=500)
    empty_sphere_fig = visualization.create_empty_figure("Overall Direction Sphere")
    empty_polar_fig = visualization.create_empty_figure("Polar Direction Map")

    results_card_content = create_results_card({})
    alerts = []
    fiber_legend_list_children = []
    current_legend_section_style = hidden_legend_section_style
    initial_visibility_state = {} 
    export_data_payload = {"Individual Fibers": [], "Overall Summary": {}}
    current_numerical_results_style = hidden_numerical_results_style
    select_deselect_buttons_disabled = True # Por defecto, deshabilitados

    if list_of_contents is None or not list_of_contents:
        # print("DEBUG: update_graphs_and_results - No contents, returning empty.") 
        alerts.append(dbc.Alert(
            "Drag and drop or select .wrl files to start.", color="info", dismissable=True, duration=8000,
            style={'position': 'fixed', 'top': '20px', 'left': '23rem', 'right': '3rem', 'zIndex': 1050, 'width': 'auto'}))
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, None, alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                current_legend_section_style, fiber_legend_list_children,
                export_data_payload, hidden_numerical_results_style, initial_visibility_state.copy(),
                select_deselect_buttons_disabled, select_deselect_buttons_disabled)

    if len(list_of_contents) > MAX_FILES:
        error_message = f"Error: You attempted to upload {len(list_of_contents)} files. The maximum allowed is {MAX_FILES}."
        alerts.append(dbc.Alert(error_message, color="danger", dismissable=True))
        # print(f"DEBUG: update_graphs_and_results - Too many files: {len(list_of_contents)}") 
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, None, alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                current_legend_section_style, fiber_legend_list_children,
                export_data_payload, hidden_numerical_results_style, initial_visibility_state.copy(),
                select_deselect_buttons_disabled, select_deselect_buttons_disabled)

    fiber_data_list = []
    temp_file_paths = []
    for i, (content, name) in enumerate(zip(list_of_contents, list_of_names)):
        if name and not name.lower().endswith('.wrl'):
            alerts.append(dbc.Alert(f"File '{name}' skipped: not a .wrl file.", color="warning", dismissable=True, duration=5000))
            continue
        content_type, content_string = content.split(',')
        decoded_content = base64.b64decode(content_string)
        if len(decoded_content) > MAX_FILE_SIZE_BYTES:
            alerts.append(dbc.Alert(f"File '{name}' skipped: exceeds max size {MAX_FILE_SIZE_MB}MB.", color="warning", dismissable=True, duration=5000))
            continue
        try:
            fd, temp_file_path = tempfile.mkstemp(suffix=".wrl", prefix="upload_")
            temp_file_paths.append(temp_file_path)
            with os.fdopen(fd, 'wb') as tmp: tmp.write(decoded_content)
            extracted_segments = file_parser.parse_wrl(temp_file_path)
            if extracted_segments:
                line_properties = analysis.calculate_3d_line_properties(extracted_segments)
                if line_properties:
                    fiber_data_list.append({'filename': name, 'segments': extracted_segments, 'properties': line_properties})
                else: alerts.append(dbc.Alert(f"File '{name}': parsed, no properties.", color="warning", dismissable=True))
            else: alerts.append(dbc.Alert(f"File '{name}': parse failed.", color="danger", dismissable=True))
        except Exception as e: alerts.append(dbc.Alert(f"Error processing '{name}': {e}", color="danger", dismissable=True))
    for path in temp_file_paths:
        try: os.remove(path)
        except OSError as e: print(f"Error deleting temp file {path}: {e}")

    if not fiber_data_list:
        # print("DEBUG: update_graphs_and_results - No valid fiber data after processing.") 
        if not any(alert.color == "danger" for alert in alerts):
             alerts.append(dbc.Alert("No valid data from .wrl files.", color="info", dismissable=True))
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, None, alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                current_legend_section_style, fiber_legend_list_children,
                export_data_payload, hidden_numerical_results_style, initial_visibility_state.copy(),
                select_deselect_buttons_disabled, select_deselect_buttons_disabled)

    try:
        plot_outputs = visualization.plot_fibers_for_layout(fiber_data_list)
        export_data_payload = plot_outputs.get('export_data', {"Individual Fibers": [], "Overall Summary": {}})
        summary_for_card = export_data_payload.get("Overall Summary", {})
        results_card_content = create_results_card(summary_for_card)
        current_numerical_results_style = visible_numerical_results_style if results_card_content else hidden_numerical_results_style

        if plot_outputs.get('legend_data') and len(plot_outputs['legend_data']) > 0:
            current_legend_section_style = visible_legend_section_style
            select_deselect_buttons_disabled = False # Habilitar botones si hay datos
            for i, item in enumerate(plot_outputs['legend_data']): 
                filename = item['filename']
                initial_visibility_state[filename] = True 
                
                legend_item_style = { 
                    'display': 'flex', 'alignItems': 'center', 'marginBottom': '5px',
                    'whiteSpace': 'nowrap', 'paddingRight': '10px' 
                }
                legend_item_div = html.Div([
                    dbc.Button(
                        html.I(className="fas fa-eye"), 
                        id={'type': 'visibility-btn', 'index': filename},
                        color="link", size="sm", className="me-1 p-0 border-0 shadow-none", 
                        style={'lineHeight': '1', 'verticalAlign': 'middle', 'color': TEXT_COLOR_LIGHT} 
                    ),
                    html.Span(filename, className="ms-1", style={'verticalAlign': 'middle', 'color': TEXT_COLOR_LIGHT, 'cursor': 'default'})
                ], style=legend_item_style)
                fiber_legend_list_children.append(legend_item_div)
        else:
            current_legend_section_style = hidden_legend_section_style
            # select_deselect_buttons_disabled permanece True
        
        # print(f"DEBUG: update_graphs_and_results - FINAL initial_visibility_state before return: {initial_visibility_state}") 
        return (plot_outputs['main_3d'], plot_outputs['sphere'], plot_outputs['polar'],
                results_card_content, alerts,
                visible_graph_wrapper_style, visible_graph_wrapper_style,
                current_legend_section_style, fiber_legend_list_children,
                export_data_payload, current_numerical_results_style, initial_visibility_state.copy(),
                select_deselect_buttons_disabled, select_deselect_buttons_disabled)
    except Exception as e:
        # print(f"DEBUG: update_graphs_and_results - EXCEPTION during plotting: {e}") 
        alerts.append(dbc.Alert(f"Error generating plots: {str(e)}", color="danger", dismissable=True))
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, create_results_card({"error": "Error"}), alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                hidden_legend_section_style, [], export_data_payload,
                hidden_numerical_results_style, initial_visibility_state.copy(),
                True, True) # Deshabilitar botones en caso de error

# --- Callback para actualizar SOLO el store de visibilidad al hacer clic en un botón de ojo ---
@app.callback(
    Output('visibility-store', 'data', allow_duplicate=True),
    Input({'type': 'visibility-btn', 'index': ALL}, 'n_clicks'), 
    State('visibility-store', 'data'),
    prevent_initial_call=True
)
def handle_visibility_button_click_update_store(n_clicks_list, current_visibility_data):
    ctx = dash.callback_context 
    if not ctx.triggered:
        # print("DEBUG: handle_click - No trigger, preventing update.")
        raise dash.exceptions.PreventUpdate

    triggered_input = ctx.triggered[0] 
    prop_id_str = triggered_input['prop_id'] 
    value = triggered_input['value'] 

    if value is None:
        # print(f"DEBUG: handle_click - Triggered by n_clicks being None for {prop_id_str}. This is likely an initial render of the button. Preventing update.")
        raise dash.exceptions.PreventUpdate
    
    if '.' not in prop_id_str: 
        # print(f"DEBUG: handle_click - Unexpected prop_id_str format: {prop_id_str}")
        raise dash.exceptions.PreventUpdate
        
    id_str = prop_id_str.rsplit('.', 1)[0] 
    
    try:
        component_id = json.loads(id_str) 
    except json.JSONDecodeError:
        # print(f"DEBUG: handle_click - Failed to parse component ID from: {id_str}")
        raise dash.exceptions.PreventUpdate

    if not isinstance(component_id, dict) or 'index' not in component_id or component_id.get('type') != 'visibility-btn':
        # print(f"DEBUG: handle_click - Parsed component ID is not as expected: {component_id}")
        raise dash.exceptions.PreventUpdate
        
    filename_clicked = component_id['index']
    # print(f"DEBUG: handle_visibility_button_click_update_store - Filename clicked: {filename_clicked}")
    
    if current_visibility_data is None: 
        # print("DEBUG: handle_visibility_button_click_update_store - current_visibility_data is None, PREVENTING")
        raise dash.exceptions.PreventUpdate

    current_file_visibility = current_visibility_data.get(filename_clicked, True) 
    new_visibility_for_file = not current_file_visibility
    
    updated_store_data = current_visibility_data.copy() 
    updated_store_data[filename_clicked] = new_visibility_for_file
    # print(f"DEBUG: handle_visibility_button_click_update_store - Updated store data for {filename_clicked}: {new_visibility_for_file}")
    
    return updated_store_data

# --- Callbacks para los botones "Seleccionar Todo" y "Deseleccionar Todo" ---
@app.callback(
    Output('visibility-store', 'data', allow_duplicate=True),
    Input('select-all-btn', 'n_clicks'),
    State('visibility-store', 'data'),
    State({'type': 'visibility-btn', 'index': ALL}, 'id'), # Obtener los IDs de todos los botones de ojo
    prevent_initial_call=True
)
def select_all_fibers(n_clicks, current_visibility_data, all_button_ids):
    if n_clicks is None or not all_button_ids:
        raise dash.exceptions.PreventUpdate
    
    print("DEBUG: select_all_fibers - Clicked")
    updated_visibility_data = current_visibility_data.copy() if current_visibility_data else {}
    for button_id_dict in all_button_ids:
        filename = button_id_dict['index']
        updated_visibility_data[filename] = True
    print(f"DEBUG: select_all_fibers - Updated store: {updated_visibility_data}")
    return updated_visibility_data

@app.callback(
    Output('visibility-store', 'data', allow_duplicate=True),
    Input('deselect-all-btn', 'n_clicks'),
    State('visibility-store', 'data'),
    State({'type': 'visibility-btn', 'index': ALL}, 'id'), # Obtener los IDs de todos los botones de ojo
    prevent_initial_call=True
)
def deselect_all_fibers(n_clicks, current_visibility_data, all_button_ids):
    if n_clicks is None or not all_button_ids:
        raise dash.exceptions.PreventUpdate

    print("DEBUG: deselect_all_fibers - Clicked")
    updated_visibility_data = current_visibility_data.copy() if current_visibility_data else {}
    for button_id_dict in all_button_ids:
        filename = button_id_dict['index']
        updated_visibility_data[filename] = False
    print(f"DEBUG: deselect_all_fibers - Updated store: {updated_visibility_data}")
    return updated_visibility_data


# --- Callback para actualizar TODOS los iconos de los botones basado en el Store ---
@app.callback(
    Output({'type': 'visibility-btn', 'index': ALL}, 'children', allow_duplicate=True),
    Input('visibility-store', 'data'),
    State({'type': 'visibility-btn', 'index': ALL}, 'id'), 
    prevent_initial_call=True
)
def update_button_icons_from_store(visibility_data, button_ids):
    # print(f"DEBUG: update_button_icons_from_store - INICIO - visibility_data: {visibility_data}")
    if visibility_data is None or button_ids is None:
        # print("DEBUG: update_button_icons_from_store - PREVENTING: visibility_data or button_ids is None")
        raise dash.exceptions.PreventUpdate
    
    new_icons_children = []
    for i, button_id_dict in enumerate(button_ids): 
        filename = button_id_dict['index']
        is_visible = visibility_data.get(filename, True) 
        icon_class = "fas fa-eye" if is_visible else "fas fa-eye-slash"
        new_icons_children.append(html.I(className=icon_class))
        # print(f"DEBUG: update_button_icons_from_store - Button {i} (File: {filename}), Icon set to: {icon_class} (is_visible: {is_visible})")
    
    # print(f"DEBUG: update_button_icons_from_store - FIN - Returning {len(new_icons_children)} icons.")
    return new_icons_children

# --- Callback para actualizar la visibilidad del gráfico 3D basado en el Store ---
@app.callback(
    Output('main-3d-plot', 'figure', allow_duplicate=True),
    Input('visibility-store', 'data'), 
    State('main-3d-plot', 'figure'),
    prevent_initial_call=True 
)
def update_plot_visibility_from_store(visibility_data, current_figure_dict):
    # print(f"DEBUG: update_plot_visibility_from_store - INICIO - visibility_data: {visibility_data}")
    if current_figure_dict is None or not current_figure_dict.get('data') or visibility_data is None:
        # print("DEBUG: update_plot_visibility_from_store - PREVENTING: Figure or visibility_data is None or figure has no data.")
        raise dash.exceptions.PreventUpdate

    figure_data_actually_changed = False
    for i, trace_dict in enumerate(current_figure_dict['data']): 
        if 'legendgroup' in trace_dict and trace_dict.get('legendgroup') is not None:
            filename = trace_dict['legendgroup']
            current_trace_actual_visibility = trace_dict.get('visible', True)
            desired_visibility_from_store = visibility_data.get(filename, current_trace_actual_visibility) 
            
            if current_trace_actual_visibility != desired_visibility_from_store:
                trace_dict['visible'] = desired_visibility_from_store
                figure_data_actually_changed = True
                # print(f"DEBUG: update_plot_visibility_from_store - CHANGED Trace {i} (File: {filename}) visibility to {desired_visibility_from_store}")
    
    if not figure_data_actually_changed:
        # print("DEBUG: update_plot_visibility_from_store - No actual changes to trace visibility, PREVENTING UPDATE.")
        raise dash.exceptions.PreventUpdate
    
    # print(f"DEBUG: update_plot_visibility_from_store - FIN - Returning updated figure because changes were made.")
    return current_figure_dict

# --- Callbacks de Exportación (sin cambios) ---
@app.callback(
    Output("download-csv", "data"), Input("export-csv-button", "n_clicks"),
    State("export-data-store", "data"), prevent_initial_call=True,
)
def func_export_csv(n_clicks, stored_data):
    if not n_clicks or not stored_data or not stored_data.get("Individual Fibers"):
        raise dash.exceptions.PreventUpdate
    try:
        df_individual = pd.DataFrame(stored_data["Individual Fibers"])
        csv_string = df_individual.to_csv(index=False, encoding='utf-8')
        if stored_data.get("Overall Summary") and stored_data["Overall Summary"]:
            csv_string += "\n\nOverall Summary\n"
            summary_list = [stored_data["Overall Summary"]] if isinstance(stored_data["Overall Summary"], dict) else stored_data["Overall Summary"]
            overall_df = pd.DataFrame(summary_list)
            csv_string += overall_df.to_csv(index=False, encoding='utf-8')
        else:
            csv_string += "\n\nOverall Summary\nNo overall summary data available.\n"
        return dict(content=csv_string, filename="fiber_analysis_results.csv", type="text/csv", base64=False)
    except Exception as e:
        print(f"Error during CSV export: {e}")
        raise dash.exceptions.PreventUpdate

@app.callback(
    Output("download-json", "data"), Input("export-json-button", "n_clicks"),
    State("export-data-store", "data"), prevent_initial_call=True,
)
def func_export_json(n_clicks, stored_data):
    if not n_clicks or not stored_data:
        raise dash.exceptions.PreventUpdate
    try:
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer): return int(obj)
            elif isinstance(obj, np.floating): return float(obj)
            elif isinstance(obj, np.ndarray): return obj.tolist()
            elif isinstance(obj, dict): return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list): return [convert_numpy_types(i) for i in obj]
            return obj
        cleaned_data = convert_numpy_types(stored_data)
        content = json.dumps(cleaned_data, indent=4, ensure_ascii=False)
        return dict(content=content, filename="fiber_analysis_results.json", type="application/json", base64=False)
    except Exception as e:
        print(f"Error during JSON export: {e}")
        raise dash.exceptions.PreventUpdate

# --- Bloque para ejecutar la app (sin cambios) ---
if __name__ == '__main__':
    port = 8050
    if os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        url = f"http://127.0.0.1:{port}/"
        def open_browser():
            try: webbrowser.open_new_tab(url)
            except Exception as e: print(f"Could not open browser: {e}")
        Timer(1, open_browser).start()
    app.run(debug=True, port=port)
