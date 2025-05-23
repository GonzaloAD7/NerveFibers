import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import dash_bootstrap_components as dbc
import base64
import io
import os
import tempfile
import plotly.graph_objects as go
import pandas as pd # For CSV export
import json # For JSON export
import numpy as np # For numpy type conversion in JSON export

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
LOADING_SPINNER_COLOR = '#007BFF' 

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
    "color": TEXT_COLOR_LIGHT 
}

fiber_legend_list_style = {
    'overflowY': 'auto', 
    'overflowX': 'auto', 
    'padding': '0.5rem',
    'border': f'1px solid {TEXT_COLOR_LIGHT}20', 
    'borderRadius': '5px',
    'maxHeight': 'calc(100vh - 32rem)' 
}


app.layout = html.Div(style={'backgroundColor': PAGE_BACKGROUND_COLOR, 'minHeight': '100vh'}, children=[
    dcc.Store(id='export-data-store'), 
    dcc.Download(id='download-csv'),
    dcc.Download(id='download-json'),
    html.Div( # Sidebar
        [
            html.Div([ # Top section of sidebar
                html.H2("Nerve Fibers Direction Analyzer", className="display-6", style={'color': TEXT_COLOR_LIGHT, 'textAlign':'center', 'marginBottom':'2rem'}),
                
                dbc.DropdownMenu(
                    label="Exportar Resultados",
                    children=[
                        dbc.DropdownMenuItem("Exportar como CSV", id="export-csv-button", n_clicks=0),
                        dbc.DropdownMenuItem("Exportar como JSON", id="export-json-button", n_clicks=0),
                    ],
                    color="light", 
                    size="md", # Corrected from bs_size to size
                    className="mb-2 w-100", # Removed sidebar-button here, will be targeted by .dropdown-menu-button .btn
                    menu_variant="dark",
                    group=True, # To make it behave like a button group for styling
                    toggle_class_name="dropdown-menu-button" # Custom class for the toggle
                ),
                dbc.Button("Botón Vacío 1", id="empty-button-1",  className="mb-2 w-100 sidebar-button", disabled=True),
                dbc.Button("Botón Vacío 2", id="empty-button-2",  className="mb-3 w-100 sidebar-button", disabled=True),
            ]),
            
            html.Div(id='fiber-legend-section-wrapper', style={'display': 'none', 'flexGrow': 1, 'display':'flex', 'flexDirection':'column', 'minHeight':0}, children=[
                html.H5("Selected Files", id='fiber-legend-title', style={'color': TEXT_COLOR_LIGHT, 'marginTop': '1rem', 'marginBottom':'0.5rem', 'textAlign':'center'}),
                html.Div(id='fiber-legend-list', style=fiber_legend_list_style) 
            ]),
            
            dcc.Upload( 
                id='upload-data',
                children=dbc.Button(
                    "Cargar Nuevas Fibras (.wrl)",
                    id='upload-button-styled', 
                    className="w-100 sidebar-button", 
                    style={'paddingTop': '0.75rem', 'paddingBottom': '0.75rem', 'fontSize': '1.1rem', 'marginTop': '1rem'} 
                ),
                multiple=True,
                style={'textAlign': 'center', 'marginTop': 'auto'} 
            )
        ],
        style=sidebar_style,
    ),

    html.Div(id="page-content", style=content_style, children=[ # Main content
        dcc.Loading( 
            id="loading-content-spinner", 
            type="default", 
            color=LOADING_SPINNER_COLOR, 
            children=[
                dbc.Row([
                    dbc.Col(md=9, children=[
                        html.Div(id='main-3d-plot-wrapper', children=[
                            dbc.Row(dbc.Col(dcc.Graph(id='main-3d-plot', style={'height': '60vh'})))
                        ]),
                        html.Div(id='secondary-plots-wrapper', children=[
                            dbc.Row([
                                dbc.Col(dcc.Graph(id='sphere-plot', style={'height': '35vh'}), md=6),
                                dbc.Col(dcc.Graph(id='polar-plot', style={'height': '35vh'}), md=6),
                            ], className="mt-3")
                        ])
                    ]),
                    dbc.Col(md=3, children=[
                        html.H4("Resultados Numéricos", style={'color': TEXT_COLOR_LIGHT, 'marginTop':'0rem', 'marginBottom':'1rem'}),
                        html.Div(id='results-output-area', 
                                 children="Vector Director Promedio: Aún no calculado."
                        )
                    ])
                ])
            ]
        ),
        dbc.Row(dbc.Col(html.Div(id='message-area', className="my-3"), width=12)) 
    ])
])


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
     Output('export-data-store', 'data') 
     ],
    [Input('upload-data', 'contents')],
    [State('upload-data', 'filename')]
)
def update_graphs_and_results(list_of_contents, list_of_names):
    initial_graph_wrapper_style = {'display': 'none'}
    visible_graph_wrapper_style = {'display': 'block'} 
    hidden_legend_section_style = {'display': 'none'}
    visible_legend_section_style = {'flexGrow': 1, 'display':'flex', 'flexDirection':'column', 'minHeight':0, 'marginTop': '1rem', 'marginBottom': '1rem'}

    empty_main_fig = visualization.create_empty_figure("Visualización Espacial de Fibras", height=500)
    empty_sphere_fig = visualization.create_empty_figure("Esfera de Dirección")
    empty_polar_fig = visualization.create_empty_figure("Mapa Polar de Direcciones")
    results_text = "Vector Director Promedio: Aún no calculado."
    alerts = []
    fiber_legend_list_children = [] 
    export_data_payload = {"individual_fibers": [], "overall_summary": {}}


    if list_of_contents is None or not list_of_contents:
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, 
                results_text, alerts, 
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                hidden_legend_section_style, fiber_legend_list_children,
                export_data_payload)

    current_main_wrapper_style = visible_graph_wrapper_style
    current_secondary_wrapper_style = visible_graph_wrapper_style
    current_legend_section_style = hidden_legend_section_style 

    if len(list_of_contents) > MAX_FILES:
        error_message = f"Error: Has intentado subir {len(list_of_contents)} archivos. El máximo permitido es {MAX_FILES}."
        alerts.append(dbc.Alert(error_message, color="danger", dismissable=True))
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, 
                results_text, alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                hidden_legend_section_style, fiber_legend_list_children,
                export_data_payload)

    fiber_data_list = []
    temp_file_paths = [] 
    
    for i, (content, name) in enumerate(zip(list_of_contents, list_of_names)):
        if name and not name.lower().endswith('.wrl'):
            msg = f"Archivo '{name}' omitido: no es un archivo .wrl."
            alerts.append(dbc.Alert(msg, color="warning", dismissable=True, duration=5000))
            print(msg)
            continue

        content_type, content_string = content.split(',')
        decoded_content = base64.b64decode(content_string)

        if len(decoded_content) > MAX_FILE_SIZE_BYTES:
            msg = f"Archivo '{name}' omitido: excede el tamaño máximo de {MAX_FILE_SIZE_MB} MB."
            alerts.append(dbc.Alert(msg, color="warning", dismissable=True, duration=5000))
            print(msg)
            continue
        
        try:
            fd, temp_file_path = tempfile.mkstemp(suffix=".wrl", prefix="upload_")
            temp_file_paths.append(temp_file_path)
            with os.fdopen(fd, 'wb') as tmp:
                tmp.write(decoded_content)
            
            print(f"Procesando archivo (temporal): {name} -> {temp_file_path}")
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
                    msg = f"Archivo '{name}': parseado pero no se pudieron calcular propiedades."
                    alerts.append(dbc.Alert(msg, color="warning", dismissable=True))
                    print(f"    -> {msg}") 
            else:
                msg = f"Archivo '{name}': no se pudo parsear o no se encontraron puntos."
                alerts.append(dbc.Alert(msg, color="danger", dismissable=True))
                print(f"    -> {msg}") 
        except Exception as e:
            error_msg = f"Error procesando el archivo '{name}': {str(e)}"
            print(error_msg) 
            alerts.append(dbc.Alert(error_msg, color="danger", dismissable=True))
        
    for path in temp_file_paths:
        try: os.remove(path)
        except OSError as e: print(f"Error eliminando archivo temporal {path}: {e}")


    if not fiber_data_list:
        if not any(alert.color == "danger" for alert in alerts): 
             alerts.append(dbc.Alert("No se pudieron procesar datos válidos de los archivos .wrl seleccionados.", color="info", dismissable=True))
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, 
                results_text, alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                hidden_legend_section_style, fiber_legend_list_children,
                export_data_payload)

    try:
        plot_outputs = visualization.plot_fibers_for_layout(fiber_data_list)
        export_data_payload = plot_outputs.get('export_data', {"individual_fibers": [], "overall_summary": {}}) 
        
        if plot_outputs.get('legend_data'):
            current_legend_section_style = visible_legend_section_style
            for item in plot_outputs['legend_data']:
                fiber_legend_list_children.append(
                    html.Div([
                        html.Span(item['filename'], className="fiber-legend-filename")
                    ], className="fiber-legend-item-row")
                )
        
        return (plot_outputs['main_3d'], plot_outputs['sphere'], plot_outputs['polar'], 
                plot_outputs['results_text'], alerts,
                current_main_wrapper_style, current_secondary_wrapper_style,
                current_legend_section_style, fiber_legend_list_children,
                export_data_payload)
    except Exception as e:
        plot_error_msg = f"Error generando los gráficos: {str(e)}"
        print(plot_error_msg)
        alerts.append(dbc.Alert(plot_error_msg, color="danger", dismissable=True))
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig, 
                "Error al generar resultados.", alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                hidden_legend_section_style, fiber_legend_list_children,
                export_data_payload)

# --- Callbacks for Exporting Data ---
@app.callback(
    Output("download-csv", "data"),
    Input("export-csv-button", "n_clicks"),
    State("export-data-store", "data"),
    prevent_initial_call=True,
)
def func_export_csv(n_clicks, stored_data):
    if not n_clicks or not stored_data or not stored_data.get("Fibras Individuales"):
        print("Preventing CSV export due to no clicks or no data.")
        raise dash.exceptions.PreventUpdate

    try:
        df_individual = pd.DataFrame(stored_data["Fibras Individuales"])
        
        csv_string = df_individual.to_csv(index=False, encoding='utf-8')
        
        if stored_data.get("Resumen General") and stored_data["Resumen General"]: 
            csv_string += "\n\nResumen General\n"
            overall_df = pd.DataFrame([stored_data["Resumen General"]]) 
            csv_string += overall_df.to_csv(index=False, encoding='utf-8')
        else:
            csv_string += "\n\nResumen General\nNo hay datos de resumen general disponibles.\n"

        return dict(content=csv_string, filename="resultados_analisis_fibras.csv", type="text/csv", base64=False)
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
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(i) for i in obj]
            return obj

        cleaned_data = convert_numpy_types(stored_data)
        content = json.dumps(cleaned_data, indent=4, ensure_ascii=False)
        return dict(content=content, filename="resultados_analisis_fibras.json", type="application/json", base64=False)
    except Exception as e:
        print(f"Error during JSON export: {e}")
        raise dash.exceptions.PreventUpdate


if __name__ == '__main__':
    app.run(debug=True, port=8050)
