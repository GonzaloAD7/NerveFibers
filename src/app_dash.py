import dash
from dash import dcc, html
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

import file_parser 
import analysis
import visualization 

# Configuration
MAX_FILES = 1000 
MAX_FILE_SIZE_MB = 5 
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
server = app.server 

PAGE_BACKGROUND_COLOR = '#121212' 
SIDEBAR_BACKGROUND_COLOR = '#1E1E1E' 
TEXT_COLOR_LIGHT = '#FFFFFF' 
TEXT_COLOR_MUTED = '#adb5bd'
LOADING_SPINNER_COLOR = '#007BFF' 
TITLE_BORDER_COLOR = '#444'

sidebar_style = {
    "position": "fixed",
    "top": 0,
    "left": 0,
    "bottom": 0,
    "width": "20rem", 
    "padding": "2rem 1rem",
    "background-color": SIDEBAR_BACKGROUND_COLOR,
    "color": TEXT_COLOR_LIGHT,
    "display": "flex", 
    "flexDirection": "column",
}

content_style = {
    "margin-left": "22rem", 
    "margin-right": "2rem",
    "padding": "2rem 1rem",
    "background-color": PAGE_BACKGROUND_COLOR, 
    "min-height": "100vh",
    "color": TEXT_COLOR_LIGHT,
    "display": "flex", 
    "flexDirection": "column" 
}

fiber_legend_list_style = {
    'overflowY': 'auto', 
    'overflowX': 'auto', 
    'padding': '0.5rem',
    'border': f'1px solid {TEXT_COLOR_LIGHT}20', 
    'borderRadius': '5px',
    'maxHeight': 'calc(100vh - 25rem)' 
}

loading_component_style = {
    'flexGrow': 1, 
    'display': 'flex',
    'flexDirection': 'column',
    'position': 'relative' 
}

main_title_style = {
    'color': TEXT_COLOR_LIGHT,
    'textAlign': 'center',
    'marginBottom': '1.5rem', 
    'paddingBottom': '1rem', 
    'borderBottom': f'1px solid {TITLE_BORDER_COLOR}', 
    'fontSize': '1.75rem' 
}


app.layout = html.Div(style={'backgroundColor': PAGE_BACKGROUND_COLOR, 'minHeight': '100vh'}, children=[
    dcc.Store(id='export-data-store'), 
    dcc.Download(id='download-csv'),
    dcc.Download(id='download-json'),
    html.Div( # Sidebar
        [
            # Section 1: Title
            html.H2("Nerve Fibers Direction Analyzer", 
                    className="display-6", 
                    style=main_title_style), 
                 
            # Section 2: Load Button / Drag and Drop Area
            dcc.Upload(
                id='upload-data',
                children=html.Div([
                    html.Div('Drag and Drop .wrl files here', style={'marginBottom': '5px'}),
                    html.Div('or', style={'marginBottom': '5px'}),
                    dbc.Button(
                        "Click to Select Files",
                        id='upload-button-styled',
                        className="sidebar-button", # Removed w-100 if text above guides width
                        # Adjusted style for the button
                        style={'fontSize': '1rem', 'padding': '0.5rem 2.2rem', 'marginTop': '5px'}
                    )
                ]),
                multiple=True,
                style={ # Style for the dcc.Upload component itself (the drop zone)
                    'width': '100%', # Take full width of its container in the sidebar
                    'height': '150px', # Adjusted height for better visual
                    'lineHeight': 'normal', # Use 'normal' or adjust specific elements
                    'borderWidth': '2px',
                    'borderStyle': 'dashed',
                    'borderRadius': '5px',
                    'borderColor': TEXT_COLOR_MUTED, # Use existing theme color
                    'textAlign': 'center',
                    'padding': '20px 10px', # Inner padding (top/bottom, left/right)
                    'marginBottom': '1rem', # Space below the upload component
                    'color': TEXT_COLOR_LIGHT, # Text color for "Drag and Drop..."
                    'backgroundColor': SIDEBAR_BACKGROUND_COLOR, # Match sidebar
                    'display': 'flex', # Using flex to center content
                    'flexDirection': 'column', # Stack children vertically
                    'alignItems': 'center', # Center children horizontally
                    'justifyContent': 'center', # Center children vertically
                    'cursor': 'pointer' # Indicate it's interactive
                },
                # To add hover effects, you could add a className and define styles
                # in an external CSS file in your 'assets' folder. For example:
                # className='upload-dropzone',
                # Then in assets/custom.css:
                # .upload-dropzone:hover { border-color: #007BFF !important; background-color: #2a2a2a !important; }
            ),

            # Section 3: Export Button
            dbc.DropdownMenu(
                label="Export Results", 
                children=[
                    dbc.DropdownMenuItem("Export as CSV", id="export-csv-button", n_clicks=0), 
                    dbc.DropdownMenuItem("Export as JSON", id="export-json-button", n_clicks=0), 
                ],
                color="light", 
                size="md", 
                className="w-100 sidebar-button mt-2 mb-3", # Added mt-2 for top margin
                menu_variant="dark",
                group=True, 
                toggle_class_name="dropdown-menu-button" 
            ),
            
            # Section 4: Legend Area (this will take the remaining space)
            html.Div(id='fiber-legend-section-wrapper', 
                     style={'display': 'none', 'flexGrow': 1, 'display':'flex', 'flexDirection':'column', 'minHeight':0},
                     children=[
                html.H5("Selected Files", id='fiber-legend-title', style={'color': TEXT_COLOR_LIGHT, 'marginTop': '0rem', 'marginBottom':'0.5rem', 'textAlign':'center'}), 
                html.Div(id='fiber-legend-list', style=fiber_legend_list_style) 
            ]),
            
        ],
        style=sidebar_style,
    ),

    html.Div(id="page-content", style=content_style, children=[ # Main content
        dcc.Loading( 
            id="loading-content-spinner", 
            type="default", 
            color=LOADING_SPINNER_COLOR,
            style=loading_component_style, 
            parent_style={'flexGrow': 1, 'display':'flex'}, 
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

def create_results_card(summary_data):
    """Helper function to create the results card in English."""
    if not summary_data or not isinstance(summary_data, dict) or not any(summary_data.values()): 
        return None 

    def format_value(value, precision=3, suffix=""):
        if value is None:
            return "N/A"
        try:
            return f"{float(value):.{precision}f}{suffix}"
        except (ValueError, TypeError):
            return str(value) 

    vx = summary_data.get("Average Direction Vector X")
    vy = summary_data.get("Average Direction Vector Y")
    vz = summary_data.get("Average Direction Vector Z")
    vector_str = f"[{format_value(vx)}, {format_value(vy)}, {format_value(vz)}]" if all(v is not None for v in [vx,vy,vz]) else "N/A"

    card_content = [
        dbc.CardHeader("Average Direction Vector", className="results-card-header"), 
        dbc.CardBody([
            dbc.Row([ 
                dbc.Col("Vector:", width="auto", className="results-label"), 
                dbc.Col(vector_str, className="results-value"),
            ], className="mb-3 align-items-center"),

            html.H6("Angles with Cartesian Axes:", className="card-subtitle"), 
            dbc.Row([
                dbc.Col("X-Axis:", width="auto", className="results-label"), 
                dbc.Col(format_value(summary_data.get("Angle X (degrees)"), precision=1, suffix="°"), className="results-value"),
            ], className="mb-1 align-items-center"),
            dbc.Row([
                dbc.Col("Y-Axis:", width="auto", className="results-label"), 
                dbc.Col(format_value(summary_data.get("Angle Y (degrees)"), precision=1, suffix="°"), className="results-value"),
            ], className="mb-1 align-items-center"),
            dbc.Row([
                dbc.Col("Z-Axis:", width="auto", className="results-label"), 
                dbc.Col(format_value(summary_data.get("Angle Z (degrees)"), precision=1, suffix="°"), className="results-value"),
            ], className="mb-3 align-items-center"),

            html.H6("Polar Coordinates:", className="card-subtitle"), 
            dbc.Row([
                dbc.Col("r (horizontality):", width="auto", className="results-label"), 
                dbc.Col(format_value(summary_data.get("Polar Coordinate r"), precision=2), className="results-value"),
            ], className="mb-1 align-items-center"),
            dbc.Row([
                dbc.Col("θ (azimuthal):", width="auto", className="results-label"), 
                dbc.Col(format_value(summary_data.get("Polar Coordinate θ (degrees)"), precision=1, suffix="°"), className="results-value"),
            ], className="align-items-center"),
        ], className="results-card-body")
    ]
    return dbc.Card(card_content, className="mb-3 results-card")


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
     Output('numerical-results-section-wrapper', 'style') 
     ],
    [Input('upload-data', 'contents')],
    [State('upload-data', 'filename')]
)
def update_graphs_and_results(list_of_contents, list_of_names):
    initial_graph_wrapper_style = {'display': 'none'}
    visible_graph_wrapper_style = {'display': 'block'} 
    hidden_legend_section_style = {'display': 'none'}
    # This style makes the legend section visible and allows it to grow
    visible_legend_section_style = {
        'display': 'flex', 
        'flexDirection': 'column', 
        'flexGrow': 1, 
        'minHeight': '100px', 
        'marginTop': '0rem', 
        'marginBottom': '1rem'
    }
    
    hidden_numerical_results_style = {'display': 'none'}
    visible_numerical_results_style = {'display': 'block', 'height': '100%'} 


    empty_main_fig = visualization.create_empty_figure("Spatial Fiber Visualization", height=500) 
    empty_sphere_fig = visualization.create_empty_figure("Overall Direction Sphere") 
    empty_polar_fig = visualization.create_empty_figure("Polar Direction Map") 
    
    results_card_content = create_results_card({}) 
    alerts = []
    fiber_legend_list_children = [] 
    export_data_payload = {"Individual Fibers": [], "Overall Summary": {}} 
    current_numerical_results_style = hidden_numerical_results_style


    if list_of_contents is None or not list_of_contents:
        alerts.append(dbc.Alert(
            "Drag and drop or select .wrl files to start.",
            color="info",
            dismissable=True,
            duration=8000,
            style={
                'position': 'fixed',
                'top': '20px',      # Adjust as needed for spacing from the top
                'left': '23rem',    # (sidebar width 20rem + content margin-left 2rem + content padding-left 1rem)
                'right': '3rem',    # (content margin-right 2rem + content padding-right 1rem)
                'zIndex': 1050,     # Ensure it's above other content
                'width': 'auto'     # Let left/right define width
            }
        ))
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig,
                None, alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                hidden_legend_section_style, fiber_legend_list_children,
                export_data_payload,
                hidden_numerical_results_style)

    current_main_wrapper_style = visible_graph_wrapper_style
    current_secondary_wrapper_style = visible_graph_wrapper_style
    current_legend_section_style = hidden_legend_section_style 

    if len(list_of_contents) > MAX_FILES:
        error_message = f"Error: You attempted to upload {len(list_of_contents)} files. The maximum allowed is {MAX_FILES}." 
        alerts.append(dbc.Alert(error_message, color="danger", dismissable=True))
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, 
                None, alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                hidden_legend_section_style, fiber_legend_list_children,
                export_data_payload,
                hidden_numerical_results_style)

    fiber_data_list = []
    temp_file_paths = [] 
    
    for i, (content, name) in enumerate(zip(list_of_contents, list_of_names)):
        if name and not name.lower().endswith('.wrl'):
            msg = f"File '{name}' skipped: not a .wrl file." 
            alerts.append(dbc.Alert(msg, color="warning", dismissable=True, duration=5000))
            print(msg)
            continue
        
        content_type, content_string = content.split(',')
        decoded_content = base64.b64decode(content_string)

        if len(decoded_content) > MAX_FILE_SIZE_BYTES:
            msg = f"File '{name}' skipped: exceeds maximum size of {MAX_FILE_SIZE_MB} MB." 
            alerts.append(dbc.Alert(msg, color="warning", dismissable=True, duration=5000))
            print(msg)
            continue
        
        try:
            fd, temp_file_path = tempfile.mkstemp(suffix=".wrl", prefix="upload_")
            temp_file_paths.append(temp_file_path)
            with os.fdopen(fd, 'wb') as tmp:
                tmp.write(decoded_content)
            
            print(f"Processing temporary file: {name} -> {temp_file_path}") 
            extracted_segments = file_parser.parse_wrl(temp_file_path) 

            if extracted_segments:
                line_properties = analysis.calculate_3d_line_properties(extracted_segments)
                if line_properties:
                    fiber_data_list.append({
                        'filename': name, 
                        'segments': extracted_segments,
                        'properties': line_properties
                    })
                else:
                    msg = f"File '{name}': parsed but properties could not be calculated." 
                    alerts.append(dbc.Alert(msg, color="warning", dismissable=True))
                    print(f"    -> {msg}") 
            else:
                msg = f"File '{name}': could not be parsed or no points found." 
                alerts.append(dbc.Alert(msg, color="danger", dismissable=True))
                print(f"    -> {msg}") 
        except Exception as e:
            error_msg = f"Error processing file '{name}': {str(e)}" 
            print(error_msg) 
            alerts.append(dbc.Alert(error_msg, color="danger", dismissable=True))
        
    for path in temp_file_paths:
        try: os.remove(path)
        except OSError as e: print(f"Error deleting temporary file {path}: {e}")


    if not fiber_data_list:
        if not any(alert.color == "danger" for alert in alerts): 
             alerts.append(dbc.Alert("Could not process valid data from the selected .wrl files.", color="info", dismissable=True)) 
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, 
                None, alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                hidden_legend_section_style, fiber_legend_list_children,
                export_data_payload,
                hidden_numerical_results_style)

    try:
        plot_outputs = visualization.plot_fibers_for_layout(fiber_data_list)
        export_data_payload = plot_outputs.get('export_data', {"Individual Fibers": [], "Overall Summary": {}}) 
        
        summary_for_card = export_data_payload.get("Overall Summary", {})
        results_card_content = create_results_card(summary_for_card)
        
        if results_card_content: 
            current_numerical_results_style = visible_numerical_results_style
        else: 
             results_card_content = "" 
             current_numerical_results_style = hidden_numerical_results_style


        if plot_outputs.get('legend_data') and len(plot_outputs['legend_data']) > 0: 
            current_legend_section_style = visible_legend_section_style 
            for item in plot_outputs['legend_data']:
                fiber_legend_list_children.append(
                    html.Div([
                        html.Span(item['filename'], className="fiber-legend-filename")
                    ], className="fiber-legend-item-row")
                )
        else: 
            current_legend_section_style = hidden_legend_section_style
            fiber_legend_list_children = [] 
        
        return (plot_outputs['main_3d'], plot_outputs['sphere'], plot_outputs['polar'], 
                results_card_content, alerts,
                current_main_wrapper_style, current_secondary_wrapper_style,
                current_legend_section_style, fiber_legend_list_children,
                export_data_payload,
                current_numerical_results_style)
    except Exception as e:
        plot_error_msg = f"Error generating plots: {str(e)}" 
        print(plot_error_msg)
        alerts.append(dbc.Alert(plot_error_msg, color="danger", dismissable=True))
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, 
                create_results_card({"error": "Error generating results"}), alerts, 
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                hidden_legend_section_style, fiber_legend_list_children,
                export_data_payload,
                visible_numerical_results_style) 

# --- Callbacks for Exporting Data (no changes from previous version) ---
@app.callback(
    Output("download-csv", "data"),
    Input("export-csv-button", "n_clicks"),
    State("export-data-store", "data"),
    prevent_initial_call=True,
)
def func_export_csv(n_clicks, stored_data):
    if not n_clicks or not stored_data or not stored_data.get("Individual Fibers"): 
        print("Preventing CSV export due to no clicks or no data.")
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
    Output("download-json", "data"),
    Input("export-json-button", "n_clicks"),
    State("export-data-store", "data"),
    prevent_initial_call=True,
)
def func_export_json(n_clicks, stored_data):
    if not n_clicks or not stored_data:
        print("Preventing JSON export due to no clicks or no data.")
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

if __name__ == '__main__':
    app.run(debug=True, port=8050)
