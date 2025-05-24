### File: src/app_dash.py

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
    'border': f'1px solid {TEXT_COLOR_LIGHT}30',
    'borderRadius': '5px',
    'backgroundColor': f'{SIDEBAR_BACKGROUND_COLOR}e0',
    'maxHeight': '280px',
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
                    size="md",
                    className="mb-2 w-100",
                    menu_variant="dark",
                    group=True,
                    toggle_class_name="dropdown-menu-button"
                ),
                dbc.Button("Botón Vacío 1", id="empty-button-1",  className="mb-2 w-100 sidebar-button", disabled=True),
                dbc.Button("Botón Vacío 2", id="empty-button-2",  className="mb-3 w-100 sidebar-button", disabled=True),
            ]),

            html.Div(id='fiber-legend-section-wrapper', style={'display': 'none', 'margin-top': '100px'}, children=[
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
    # CHANGED: Increased marginTop to lower the section a bit
    visible_legend_section_style = {'flexGrow': 1, 'display':'flex', 'flexDirection':'column', 'minHeight':0, 'marginTop': '1.5rem', 'marginBottom': '1rem'}

    empty_main_fig = visualization.create_empty_figure("Visualización Espacial de Fibras", height=500) #
    empty_sphere_fig = visualization.create_empty_figure("Esfera de Dirección") #
    empty_polar_fig = visualization.create_empty_figure("Mapa Polar de Direcciones") #
    results_text = "Vector Director Promedio: Aún no calculado."
    alerts = []
    fiber_legend_list_children = [] # Initialize as empty. Will be populated at the end.
    export_data_payload = {"individual_fibers": [], "overall_summary": {}}
    current_legend_section_style = hidden_legend_section_style # Default to hidden

    plot_outputs = None # Initialize plot_outputs

    if list_of_contents is None or not list_of_contents:
        alerts.append(dbc.Alert("Arrastra y suelta o selecciona archivos .wrl para comenzar.", color="info", dismissable=True, duration=7000))
        # current_legend_section_style remains hidden_legend_section_style
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig,
                results_text, alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                hidden_legend_section_style, [], # Legend list empty
                export_data_payload)

    # If new files are uploaded, make the legend section visible (it will be empty during processing)
    current_legend_section_style = visible_legend_section_style
    current_main_wrapper_style = visible_graph_wrapper_style
    current_secondary_wrapper_style = visible_graph_wrapper_style

    if len(list_of_contents) > MAX_FILES:
        error_message = f"Error: Has intentado subir {len(list_of_contents)} archivos. El máximo permitido es {MAX_FILES}."
        alerts.append(dbc.Alert(error_message, color="danger", dismissable=True))
        # Even if too many files, the (empty) legend box will be visible.
        # We could optionally populate it with list_of_names here if desired, but keeping it empty is fine.
        return (empty_main_fig, empty_sphere_fig, empty_polar_fig,
                results_text, alerts,
                initial_graph_wrapper_style, initial_graph_wrapper_style,
                current_legend_section_style, [], # Legend list empty
                export_data_payload)

    fiber_data_list = []
    temp_file_paths = []

    for i, (content, name) in enumerate(zip(list_of_contents, list_of_names)):
        if name and not name.lower().endswith('.wrl'):
            msg = f"Archivo '{name}' omitido: no es un archivo .wrl."
            alerts.append(dbc.Alert(msg, color="warning", dismissable=True, duration=5000))
            continue
        content_type, content_string = content.split(',')
        decoded_content = base64.b64decode(content_string)
        if len(decoded_content) > MAX_FILE_SIZE_BYTES:
            msg = f"Archivo '{name}' omitido: excede el tamaño máximo de {MAX_FILE_SIZE_MB} MB."
            alerts.append(dbc.Alert(msg, color="warning", dismissable=True, duration=5000))
            continue
        try:
            fd, temp_file_path = tempfile.mkstemp(suffix=".wrl", prefix="upload_")
            temp_file_paths.append(temp_file_path)
            with os.fdopen(fd, 'wb') as tmp:
                tmp.write(decoded_content)
            extracted_segments = file_parser.parse_wrl(temp_file_path) #
            if extracted_segments:
                line_properties = analysis.calculate_3d_line_properties(extracted_segments) #
                if line_properties:
                    fiber_data_list.append({
                        'filename': name,
                        'segments': extracted_segments,
                        'properties': line_properties
                    }) #
                else:
                    alerts.append(dbc.Alert(f"Archivo '{name}': parseado pero no se pudieron calcular propiedades.", color="warning", dismissable=True))
            else:
                alerts.append(dbc.Alert(f"Archivo '{name}': no se pudo parsear o no se encontraron puntos.", color="danger", dismissable=True))
        except Exception as e:
            alerts.append(dbc.Alert(f"Error procesando el archivo '{name}': {str(e)}", color="danger", dismissable=True))
    for path in temp_file_paths:
        try: os.remove(path)
        except OSError: pass

    if fiber_data_list:
        try:
            plot_outputs = visualization.plot_fibers_for_layout(fiber_data_list) #
            export_data_payload = plot_outputs.get('export_data', {"individual_fibers": [], "overall_summary": {}}) #
            results_text = plot_outputs.get('results_text', "Error al obtener resultados.") #
        except Exception as e:
            alerts.append(dbc.Alert(f"Error generando los gráficos: {str(e)}", color="danger", dismissable=True))
            # plot_outputs remains None or its previous state (None here)
    else: # No data in fiber_data_list, means all files failed parsing/analysis
        if not any(alert.color == "danger" for alert in alerts): # if no specific file errors were added
            alerts.append(dbc.Alert("No se pudieron procesar datos válidos de los archivos .wrl seleccionados.", color="info", dismissable=True))
        # results_text remains "Aún no calculado"
        # empty figs will be used

    # Populate fiber_legend_list_children at the end
    final_legend_source_data = []
    if plot_outputs and plot_outputs.get('legend_data'): #
        final_legend_source_data = plot_outputs['legend_data'] # This is list of {'filename': ..., 'color': ...}
    elif list_of_names: # Fallback to initially selected names if no legend_data from plots (e.g., processing error)
        final_legend_source_data = [{'filename': name_from_upload} for name_from_upload in list_of_names]

    if final_legend_source_data:
        for item_detail in final_legend_source_data:
            file_display_name = item_detail.get('filename')
            if file_display_name:
                fiber_legend_list_children.append(
                    html.Div(file_display_name, style={
                        'padding': '4px 8px',
                        'fontSize': '0.85em',
                        'borderBottom': f'1px solid {TEXT_COLOR_LIGHT}15',
                        'whiteSpace': 'nowrap',
                        'color': TEXT_COLOR_LIGHT
                    })
                )

    # If after all processing fiber_legend_list_children is empty,
    # but files were selected (list_of_contents was not None),
    # the current_legend_section_style is already visible_legend_section_style,
    # so an empty box will be shown. This fulfills the "empty until loaded" requirement.

    # Determine which figures to display
    main_fig_to_display = plot_outputs['main_3d'] if plot_outputs else empty_main_fig #
    sphere_fig_to_display = plot_outputs['sphere'] if plot_outputs else empty_sphere_fig #
    polar_fig_to_display = plot_outputs['polar'] if plot_outputs else empty_polar_fig #

    return (main_fig_to_display, sphere_fig_to_display, polar_fig_to_display,
            results_text, alerts,
            current_main_wrapper_style, current_secondary_wrapper_style,
            current_legend_section_style, fiber_legend_list_children,
            export_data_payload)

# --- Callbacks for Exporting Data ---
@app.callback(
    Output("download-csv", "data"),
    Input("export-csv-button", "n_clicks"),
    State("export-data-store", "data"),
    prevent_initial_call=True,
)
def func_export_csv(n_clicks, stored_data):
    if not n_clicks or not stored_data or not stored_data.get("Fibras Individuales"): #
        raise dash.exceptions.PreventUpdate

    try:
        df_individual = pd.DataFrame(stored_data["Fibras Individuales"]) #
        csv_string = df_individual.to_csv(index=False, encoding='utf-8') #
        if stored_data.get("Resumen General") and stored_data["Resumen General"]: #
            csv_string += "\n\nResumen General\n" #
            overall_df = pd.DataFrame([stored_data["Resumen General"]]) #
            csv_string += overall_df.to_csv(index=False, encoding='utf-8') #
        else:
            csv_string += "\n\nResumen General\nNo hay datos de resumen general disponibles.\n" #
        return dict(content=csv_string, filename="resultados_analisis_fibras.csv", type="text/csv", base64=False) #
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
    if not n_clicks or not stored_data: #
        raise dash.exceptions.PreventUpdate
    try:
        # Ensure numpy types are converted for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer): return int(obj)
            elif isinstance(obj, np.floating): return float(obj)
            elif isinstance(obj, np.ndarray): return obj.tolist()
            elif isinstance(obj, dict): return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list): return [convert_numpy_types(i) for i in obj]
            return obj
        cleaned_data = convert_numpy_types(stored_data) #
        content = json.dumps(cleaned_data, indent=4, ensure_ascii=False) #
        return dict(content=content, filename="resultados_analisis_fibras.json", type="application/json", base64=False) #
    except Exception as e:
        print(f"Error during JSON export: {e}")
        raise dash.exceptions.PreventUpdate

if __name__ == '__main__':
    app.run(debug=True, port=8050)