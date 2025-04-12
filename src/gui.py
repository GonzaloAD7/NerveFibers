import tkinter as tk
from tkinter import filedialog, messagebox
import os

# Import functions from other modules in the project
from file_parser import parse_wrl
from analysis import calculate_3d_line_properties
from visualization import plot_multiple_fibers

MAX_FILES = 50 # Configuration constant

def select_and_process_files(root_window):
    """
    Handles multiple file selection via dialog, triggers processing and plotting,
    and closes the GUI upon successful plotting.
    """
    file_paths = filedialog.askopenfilenames(
        title=f"Selecciona hasta {MAX_FILES} archivos VRML (.wrl)",
        filetypes=[("VRML files", "*.wrl"), ("All files", "*.*")]
    )
    # Return early if no files selected, keeping the GUI open
    if not file_paths:
        print("No files selected.")
        return

    # Validate file count
    if len(file_paths) > MAX_FILES:
        messagebox.showerror("Demasiados Archivos", f"Por favor, selecciona un máximo de {MAX_FILES} archivos.")
        return # Keep GUI open

    print(f"Selected {len(file_paths)} files. Processing...")
    fiber_data_list = []
    failed_files_parsing = []
    failed_files_analysis = []
    successfully_parsed_count = 0

    # Process each selected file
    for file_path in file_paths:
        filename = os.path.basename(file_path)
        print(f"  Processing: {filename}")

        # 1. Parse the file
        extracted_segments = parse_wrl(file_path)

        if extracted_segments:
            successfully_parsed_count += 1
            # 2. Analyze the segments
            line_properties = calculate_3d_line_properties(extracted_segments)

            if line_properties:
                # Store successful result
                fiber_data_list.append({
                    'filename': filename,
                    'segments': extracted_segments,
                    'properties': line_properties
                })
            else:
                # Analysis failed after successful parsing
                print(f"    -> Failed to calculate properties for {filename}")
                failed_files_analysis.append(filename)
        else:
            # Parsing failed
            print(f"    -> Failed to parse or no points found in {filename}")
            failed_files_parsing.append(filename)

    # --- Report Results ---
    print(f"Successfully parsed {successfully_parsed_count} out of {len(file_paths)} files.")
    if failed_files_parsing:
        messagebox.showwarning("Archivos con Error de Parseo",
                                f"No se pudieron parsear o encontrar puntos en los siguientes archivos:\n\n" +
                                "\n".join(list(set(failed_files_parsing))))
    if failed_files_analysis:
            messagebox.showwarning("Archivos con Error de Análisis",
                                f"Se parsearon pero no se pudieron analizar las propiedades de:\n\n" +
                                "\n".join(list(set(failed_files_analysis))))


    # --- Plotting ---
    # Plot only if at least one fiber was fully processed (parsed AND analyzed)
    if fiber_data_list:
        print(f"Plotting {len(fiber_data_list)} fibers with calculated properties...")
        try:
            plot_multiple_fibers(fiber_data_list)
            # Close the Tkinter window ONLY after successful plotting attempt
            print("Plot shown in browser. Closing GUI window.")
            root_window.destroy()
        except Exception as plot_err:
                print(f"An error occurred during plotting: {plot_err}")
                messagebox.showerror("Error de Visualización", f"Ocurrió un error al generar el gráfico:\n{plot_err}")
                # Keep GUI open if plotting fails

    elif successfully_parsed_count > 0:
            # Parsed some files, but analysis failed for all of them
            messagebox.showinfo("Información", "Se parsearon algunos archivos, pero no se pudieron calcular propiedades para ninguno.")
            # Keep GUI open
    else:
            # No files parsed successfully
            messagebox.showinfo("Información", "No se encontraron datos válidos en los archivos seleccionados.")
            # Keep GUI open


def create_main_window():
    """Creates and runs the main Tkinter GUI window."""
    root = tk.Tk()
    root.title("Analizador Múltiple Fibras WRL")
    root.geometry("350x100") # Adjust size as needed

    # Center the window (optional)
    root.eval('tk::PlaceWindow . center')


    frame = tk.Frame(root, padx=20, pady=20)
    frame.pack(expand=True, fill=tk.BOTH)

    # Create the button, using lambda to pass the root window reference
    select_button = tk.Button(
        frame, text=f"Seleccionar Archivos WRL (max {MAX_FILES})...",
        command=lambda: select_and_process_files(root), # Pass root here
        width=30 # Adjust width as needed
    )
    select_button.pack(pady=10) # Add vertical padding

    # Start the Tkinter event loop
    root.mainloop()

    # This message prints after the window is closed
    print("Tkinter GUI closed. Script might terminate now.")

