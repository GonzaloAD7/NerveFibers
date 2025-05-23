import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk # Importar ttk para widgets temáticos
import os
from PIL import Image, ImageTk # Importar Pillow

# Import functions from other modules in the project
from file_parser_dash import parse_wrl
from analysis import calculate_3d_line_properties
from visualization_dash import plot_multiple_fibers

MAX_FILES = 1000 # Configuration constant
BACKGROUND_IMAGE_PATH = "data/input/img/gui_fondo.jpg" # Nombre de tu imagen

def select_and_process_files(root_window):
    """
    Handles multiple file selection via dialog, triggers processing and plotting,
    and closes the GUI upon successful plotting.
    """
    file_paths = filedialog.askopenfilenames(
        title=f"Selecciona hasta {MAX_FILES} archivos VRML (.wrl)",
        filetypes=[("VRML files", "*.wrl"), ("All files", "*.*")]
    )
    if not file_paths:
        print("No files selected.")
        return

    if len(file_paths) > MAX_FILES:
        messagebox.showerror("Demasiados Archivos", f"Por favor, selecciona un máximo de {MAX_FILES} archivos.")
        return

    print(f"Selected {len(file_paths)} files. Processing...")
    # (El resto de la lógica de procesamiento de archivos sigue igual)
    fiber_data_list = []
    failed_files_parsing = []
    failed_files_analysis = []
    successfully_parsed_count = 0

    for file_path in file_paths:
        filename = os.path.basename(file_path)
        print(f"  Processing: {filename}")
        extracted_segments = parse_wrl(file_path)
        if extracted_segments:
            successfully_parsed_count += 1
            line_properties = calculate_3d_line_properties(extracted_segments)
            if line_properties:
                fiber_data_list.append({
                    'filename': filename,
                    'segments': extracted_segments,
                    'properties': line_properties
                })
            else:
                print(f"    -> Failed to calculate properties for {filename}")
                failed_files_analysis.append(filename)
        else:
            print(f"    -> Failed to parse or no points found in {filename}")
            failed_files_parsing.append(filename)

    print(f"Successfully parsed {successfully_parsed_count} out of {len(file_paths)} files.")
    unique_failed_parsing = list(set(failed_files_parsing))
    unique_failed_analysis = list(set(failed_files_analysis))

    if unique_failed_parsing:
        messagebox.showwarning("Archivos con Error de Parseo",
                               f"No se pudieron parsear o encontrar puntos en los siguientes archivos:\n\n" +
                               "\n".join(unique_failed_parsing))
    if unique_failed_analysis:
         messagebox.showwarning("Archivos con Error de Análisis",
                               f"Se parsearon pero no se pudieron analizar las propiedades de:\n\n" +
                               "\n".join(unique_failed_analysis))

    if fiber_data_list:
        print(f"Plotting {len(fiber_data_list)} fibers with calculated properties...")
        try:
            plot_multiple_fibers(fiber_data_list)
            print("Plot shown in browser. Closing GUI window.")
            # root_window.destroy()
        except Exception as plot_err:
             print(f"An error occurred during plotting: {plot_err}")
             messagebox.showerror("Error de Visualización", f"Ocurrió un error al generar el gráfico:\n{plot_err}")
    elif successfully_parsed_count > 0:
         messagebox.showinfo("Información", "Se parsearon algunos archivos, pero no se pudieron calcular propiedades para ninguno.")
    else:
         if file_paths:
              messagebox.showinfo("Información", "No se encontraron datos válidos en los archivos seleccionados.")


def create_main_window():
    """Creates and runs the main Tkinter GUI window with ttk styling and background image."""
    root = tk.Tk()
    root.title("Analizador de Fibras WRL")

    window_width = 550 # Ancho deseado (un poco más grande para la imagen)
    window_height = 300 # Alto deseado

    # --- Cargar y preparar imagen de fondo ---
    try:
        # Construir la ruta a la imagen asumiendo que está en el mismo directorio que gui.py
        # Si ejecutas main.py desde fuera de 'src', necesitas ajustar la ruta
        # Por ejemplo, si gui.py está en 'src' y la imagen también:
        # script_dir = os.path.dirname(__file__)
        # image_path = os.path.join(script_dir, BACKGROUND_IMAGE_PATH)
        # O simplemente asume que la imagen está donde se ejecuta main.py:
        image_path = BACKGROUND_IMAGE_PATH

        img = Image.open(image_path)
        # Redimensionar la imagen para que se ajuste al tamaño de la ventana
        img_resized = img.resize((window_width, window_height), Image.LANCZOS)
        bg_image = ImageTk.PhotoImage(img_resized)

        background_label = tk.Label(root, image=bg_image)
        background_label.place(x=0, y=0, relwidth=1, relheight=1)
        # Guardar una referencia a la imagen para evitar que sea recolectada por el garbage collector
        background_label.image = bg_image
    except FileNotFoundError:
        print(f"Error: Imagen de fondo '{BACKGROUND_IMAGE_PATH}' no encontrada. Usando color de fondo por defecto.")
        root.configure(bg='lightgrey') # Color de fondo por defecto si la imagen no se encuentra
    except Exception as e:
        print(f"Error al cargar la imagen de fondo: {e}")
        root.configure(bg='lightgrey')


    # --- Estilo y Tema ---
    style = ttk.Style(root)
    available_themes = style.theme_names()
    if 'clam' in available_themes: style.theme_use('clam')
    elif 'vista' in available_themes: style.theme_use('vista')
    elif 'aqua' in available_themes: style.theme_use('aqua')

    # Configurar estilos para que se vean bien sobre un fondo oscuro (como la imagen)
    # Haremos que el fondo de los widgets ttk sea transparente si el tema lo permite,
    # o un color que combine. Para 'clam', podemos configurar el fondo.
    # Para otros temas, la transparencia puede ser más difícil.
    style.configure('TFrame', background='SystemTransparent' if 'aqua' in style.theme_use() else '#333333') # Fondo oscuro para el frame
    style.configure('TLabel', font=('Segoe UI', 12), padding=(0, 5, 0, 5), foreground='white', background='#333333')
    style.configure('Title.TLabel', font=('Segoe UI', 16, 'bold'), padding=(0, 10, 0, 10), foreground='white', background='#333333')
    style.configure('TButton', font=('Segoe UI', 10, 'bold'), padding=8, foreground='black') # Botón con texto negro para contraste

    # --- Marco Principal ---
    # Este frame contendrá los widgets principales y se colocará encima del fondo
    main_frame = ttk.Frame(root, style='TFrame')
    # Usar place para centrar el main_frame sobre el background_label
    # main_frame.place(relx=0.5, rely=0.5, anchor=tk.CENTER) # Esto centra el frame
    # Alternativamente, si queremos que ocupe un área específica:
    main_frame.pack(expand=True, fill=tk.NONE, pady=30, padx=30) # Añadir padding para que no esté pegado


    # --- Título dentro de la ventana ---
    title_label = ttk.Label(main_frame, text="Analizador de Fibras Nerviosas", style='Title.TLabel')
    title_label.pack(pady=(0, 20))

    # --- Botón de Selección de Archivos ---
    select_button = ttk.Button(
        main_frame,
        text=f"Seleccionar Archivos WRL (max {MAX_FILES})...",
        command=lambda: select_and_process_files(root),
        width=35,
        style='TButton'
    )
    select_button.pack(pady=(10, 10), ipady=5)

    # --- Centrar la ventana ---
    root.update_idletasks()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    center_x = int(screen_width/2 - window_width / 2)
    center_y = int(screen_height/2 - window_height / 2)
    root.geometry(f'{window_width}x{window_height}+{center_x}+{center_y}')
    root.minsize(window_width, window_height)

    root.mainloop()

    print("Tkinter GUI closed. Script might terminate now.")

