import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import base64
import io
import os
import tempfile
import plotly.graph_objects as go

# Import your existing modules
# Ensure these files are in the same directory or accessible via PYTHONPATH
import file_parser_dash as file_parser # Using the modified version
import analysis
import visualization_dash as visualization # Using the modified version

# Configuration
MAX_FILES = 1000 # Max number of files to upload at once
MAX_FILE_SIZE_MB = 5 # Max size per file in MB
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# Initialize the Dash app
# Using a Bootstrap theme for better default styling
# You might need to install dash-bootstrap-components: pip install dash-bootstrap-components
try:
    import dash_bootstrap_components as dbc
    external_stylesheets = [dbc.themes.BOOTSTRAP]
except ImportError:
    print("dash-bootstrap-components not found, using default Dash styling.")
    external_stylesheets = []

app = dash.Dash(__name__, external_stylesheets=external_stylesheets)
server = app.server # Expose server for potential deployment (e.g., Gunicorn)

# --- App Layout ---
app.layout = dbc.Container([
    dbc.Row(dbc.Col(html.H1("Analizador Interactivo de Fibras WRL", className="text-center my-4"), width=12)),

    dbc.Row(dbc.Col(dcc.Upload(
        id='upload-data',
        children=html.Div([
            'Arrastra y suelta o ',
            html.A('Selecciona Archivos WRL', className="text-primary")
        ]),
        style={
            'width': '100%',
            'height': '60px',
            'lineHeight': '60px',
            'borderWidth': '1px',
            'borderStyle': 'dashed',
            'borderRadius': '5px',
            'textAlign': 'center',
            'margin': '10px 0'
        },
        multiple=True # Allow multiple files to be uploaded
    ), width=12)),

    dbc.Row(dbc.Col(
        dcc.Loading(
            id="loading-graph",
            type="default", # or "circle", "cube", etc.
            children=[
                dcc.Graph(id='fiber-plot', style={'height': '80vh'}) # Adjust height as needed
            ]
        ), width=12
    )),

    dbc.Row(dbc.Col(html.Div(id='message-area', className="my-3"), width=12)),

    dbc.Row(dbc.Col(html.Details([
        html.Summary('Instrucciones y Notas', style={'cursor': 'pointer', 'fontWeight': 'bold'}),
        html.P(f"Carga hasta {MAX_FILES} archivos .wrl. Tamaño máximo por archivo: {MAX_FILE_SIZE_MB} MB."),
        html.P("Los archivos son procesados en el servidor y los resultados se visualizan abajo."),
        html.P("Los mensajes de error del procesamiento de archivos se mostrarán en la consola del servidor (donde ejecutaste 'python app_dash.py') y parcialmente aquí si es posible.")
    ]), width=12, className="my-4"))

], fluid=True) # fluid=True makes the container use the full width

# --- Callback to process uploaded files and update the graph ---
@app.callback(
    [Output('fiber-plot', 'figure'),
     Output('message-area', 'children')],
    [Input('upload-data', 'contents')],
    [State('upload-data', 'filename')]
)
def update_output(list_of_contents, list_of_names):
    if list_of_contents is None or not list_of_contents:
        # Return an empty figure with a prompt if no files are uploaded initially
        fig = go.Figure()
        fig.update_layout(
            title_text="Carga archivos .wrl para visualizar",
            xaxis_showgrid=False, yaxis_showgrid=False,
            xaxis_zeroline=False, yaxis_zeroline=False,
            xaxis_visible=False, yaxis_visible=False,
            height=600 # Ensure some height
        )
        return fig, ""

    if len(list_of_contents) > MAX_FILES:
        error_message = f"Error: Has intentado subir {len(list_of_contents)} archivos. El máximo permitido es {MAX_FILES}."
        # Create an empty figure with the error message
        fig = go.Figure()
        fig.update_layout(title_text=error_message, height=600)
        return fig, dbc.Alert(error_message, color="danger")

    fiber_data_list = []
    processed_files_info = []
    error_messages = []
    temp_file_paths = [] # To store paths of temporary files for cleanup

    for i, (content, name) in enumerate(zip(list_of_contents, list_of_names)):
        if name and not name.lower().endswith('.wrl'):
            msg = f"Archivo '{name}' omitido: no es un archivo .wrl."
            processed_files_info.append(html.P(msg, style={'color': 'orange'}))
            print(msg)
            continue

        content_type, content_string = content.split(',')
        decoded_content = base64.b64decode(content_string)

        if len(decoded_content) > MAX_FILE_SIZE_BYTES:
            msg = f"Archivo '{name}' omitido: excede el tamaño máximo de {MAX_FILE_SIZE_MB} MB."
            processed_files_info.append(html.P(msg, style={'color': 'orange'}))
            print(msg)
            continue
        
        try:
            # Create a temporary file to pass to parse_wrl
            # tempfile.NamedTemporaryFile creates a file that is deleted when closed.
            # We need to keep it open for parse_wrl and delete it manually after.
            # Or, ensure parse_wrl can handle BytesIO if possible (requires parser modification)
            
            # Using a temporary file that we manage
            fd, temp_file_path = tempfile.mkstemp(suffix=".wrl", prefix="upload_")
            temp_file_paths.append(temp_file_path) # Add to list for cleanup
            
            with os.fdopen(fd, 'wb') as tmp: # Open in binary write mode
                tmp.write(decoded_content)
            
            print(f"Procesando archivo (temporal): {name} -> {temp_file_path}")
            extracted_segments = file_parser.parse_wrl(temp_file_path) # Use the actual path

            if extracted_segments:
                line_properties = analysis.calculate_3d_line_properties(extracted_segments)
                if line_properties:
                    fiber_data_list.append({
                        'filename': name,
                        'segments': extracted_segments,
                        'properties': line_properties
                    })
                    processed_files_info.append(html.P(f"Archivo '{name}' procesado exitosamente.", style={'color': 'green'}))
                else:
                    msg = f"Archivo '{name}': parseado pero no se pudieron calcular propiedades."
                    processed_files_info.append(html.P(msg, style={'color': 'orange'}))
                    print(f"    -> {msg}") # Log to server console
            else:
                msg = f"Archivo '{name}': no se pudo parsear o no se encontraron puntos."
                processed_files_info.append(html.P(msg, style={'color': 'red'}))
                print(f"    -> {msg}") # Log to server console

        except Exception as e:
            error_msg = f"Error procesando el archivo '{name}': {str(e)}"
            print(error_msg) # Log to server console
            error_messages.append(html.P(error_msg, style={'color': 'red'}))
        # No finally block here for temp file deletion, handled after loop

    # Clean up all temporary files
    for path in temp_file_paths:
        try:
            os.remove(path)
            print(f"Archivo temporal eliminado: {path}")
        except OSError as e:
            print(f"Error eliminando archivo temporal {path}: {e}")


    if not fiber_data_list and not error_messages:
        if not any(name.lower().endswith('.wrl') for name in list_of_names if name):
             message = "No se seleccionaron archivos .wrl válidos."
        else:
             message = "No se pudieron procesar datos de los archivos .wrl seleccionados. Revisa la consola del servidor para más detalles."
        
        fig = go.Figure()
        fig.update_layout(title_text=message, height=600)
        return fig, dbc.Alert(message, color="warning")

    # Generate the plot using the modified visualization function
    try:
        fig = visualization.plot_multiple_fibers(fiber_data_list)
    except Exception as e:
        plot_error_msg = f"Error generando el gráfico: {str(e)}"
        print(plot_error_msg)
        fig = go.Figure() # Empty figure on error
        fig.update_layout(title_text="Error al generar el gráfico. Revisa la consola.", height=600)
        error_messages.append(html.P(plot_error_msg, style={'color': 'red'}))


    # Combine messages
    all_messages = []
    if processed_files_info:
        all_messages.append(html.H5("Estado del Procesamiento de Archivos:"))
        all_messages.extend(processed_files_info)
    if error_messages:
        all_messages.append(html.H5("Errores Adicionales:"))
        all_messages.extend(error_messages)
    
    # If using dash-bootstrap-components, you can make messages look nicer
    if external_stylesheets and any("bootstrap" in s for s in external_stylesheets):
        final_messages = [dbc.Alert(m.children if hasattr(m, 'children') else str(m) , color=m.style.get('color', 'info') if hasattr(m, 'style') else 'info', dismissable=True, duration=10000 if m.style.get('color', 'info') == 'green' else None) if isinstance(m, html.P) else m for m in all_messages]

    else: # Fallback for plain Dash
        final_messages = all_messages


    return fig, final_messages


# --- Run the app ---
if __name__ == '__main__':
    # For development, debug=True is useful.
    # For production, use a proper WSGI server like Gunicorn and set debug=False.
    app.run(debug=True, port=8050)
