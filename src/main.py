# Import the function to create the GUI from the gui module
from gui import create_main_window # Asegúrate de que gui.py esté accesible

if __name__ == "__main__":
    print("Iniciando aplicación Analizador de Fibras...")
    # create_main_window() ahora maneja el ciclo de vida de la ventana de Tkinter.
    # La ventana permanecerá abierta hasta que el usuario la cierre.
    create_main_window()
    # El script terminará cuando la ventana de Tkinter (root.mainloop()) termine.
    print("Aplicación terminada.")

