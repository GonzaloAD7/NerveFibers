# Analizador de Dirección de Fibras Nerviosas

Este proyecto es una aplicación web desarrollada en Python para el análisis y visualización de la orientación tridimensional de fibras nerviosas a partir de archivos en formato VRML (`.wrl`). La herramienta permite a los investigadores cargar conjuntos de datos de fibras, calcular sus direcciones principales individuales, estimar una dirección promedio robusta para el conjunto, y explorar estos resultados a través de una interfaz gráfica interactiva.

## Características Principales

* **Carga Múltiple de Archivos:** Permite subir y procesar múltiples archivos `.wrl` simultáneamente a través de una interfaz web.
* **Parseo de Archivos VRML:** Extracción precisa de la geometría de las fibras (segmentos de línea) interpretando los nodos `IndexedLineSet`, `Coordinate` y `coordIndex`, manejando estructuras ramificadas.
* **Análisis Direccional Individual:**
    * Cálculo del vector director principal para cada fibra mediante Análisis de Componentes Principales (PCA).
    * Cálculo del punto medio de cada fibra.
* **Estimación de Dirección Promedio Robusta:**
    * Cálculo de la dirección general promedio del conjunto de fibras utilizando el método del tensor de estructura, que es insensible al orden y al signo de los vectores individuales.
    * Ajuste de signo del vector promedio para una orientación consistente.
* **Visualización Interactiva Multi-Panel (Plotly & Dash):**
    * **Vista Espacial 3D:** Renderizado de las fibras en 3D, con la opción de superponer sus vectores directores individuales y el vector promedio general a través de un menú desplegable.
    * **Esfera de Dirección General:** Visualización de la dirección general promedio como dos flechas opuestas (indicando la línea de orientación) dentro de una esfera unitaria 3D, facilitando la comprensión de su orientación en el espacio.
    * **Mapa Polar de Direcciones:** Representación 2D de todas las direcciones de las fibras (proyectadas al hemisferio norte) en un gráfico polar. El radio indica la "horizontalidad" ($r=0$ para vertical, $r=1$ para horizontal) y el ángulo representa el azimut (0-360°). La dirección promedio se destaca con una estrella.
* **Presentación de Resultados Numéricos:** Visualización clara de los componentes del vector director promedio y sus ángulos con los ejes cartesianos.
* **Leyenda Interactiva de Fibras:** Una lista de las fibras cargadas con controles para mostrar/ocultar selectivamente cada fibra en la vista 3D principal.
* **Exportación de Datos:** Funcionalidad para exportar los resultados del análisis (vectores directores individuales, ángulos, promedio general) en formatos CSV y JSON.
* **Interfaz Web Moderna:** Desarrollada con Dash y Dash Bootstrap Components para una experiencia de usuario amigable y responsiva.
 
## Arquitectura Modular

El proyecto está estructurado en varios módulos Python para una mejor organización y mantenibilidad:

* **`app_dash.py`:** Script principal que define y ejecuta la aplicación web Dash, incluyendo el layout de la interfaz y los callbacks para la interactividad.
* **`file_parser.py`:** Contiene la lógica para leer y parsear los archivos `.wrl`, extrayendo la geometría de las fibras.
* **`analysis.py`:** Implementa los algoritmos para el análisis direccional (PCA para fibras individuales, tensor de estructura para el promedio, cálculo de ángulos).
* **`visualization.py`:** Responsable de generar todas las figuras de Plotly y preparar datos para la leyenda y exportación.
* *(Nota: `gui.py` y `main.py` corresponden a una versión anterior con Tkinter y no son el punto de entrada principal de la aplicación Dash actual).*

## Tecnologías Utilizadas

* **Python 3.x**
* **Dash:** Framework para construir aplicaciones web analíticas.
* **Plotly:** Biblioteca para la creación de gráficos interactivos.
* **Dash Bootstrap Components:** Para mejorar el estilo y layout de la aplicación Dash.
* **NumPy:** Para cálculos numéricos eficientes.
* **scikit-learn:** Para el Análisis de Componentes Principales (PCA).
* **Pillow (PIL):** Para el manejo de imágenes (usado en la versión anterior de Tkinter, y podría ser útil para futuras extensiones).

## Configuración e Instalación

1.  **Prerrequisitos:**
    * Asegúrate de tener Python 3.7 o superior instalado.
    * Se recomienda el uso de un entorno virtual.

2.  **Clonar el Repositorio (si aplica) o Descargar los Archivos:**
    ```bash
    # git clone [URL_DEL_REPOSITORIO]
    # cd [NOMBRE_DEL_PROYECTO]
    ```

3.  **Crear y Activar Entorno Virtual (Recomendado):**
    ```bash
    python -m venv venv
    # En Windows:
    # venv\Scripts\activate
    # En macOS/Linux:
    # source venv/bin/activate
    ```

4.  **Instalar Dependencias:**
    Asegúrate de tener un archivo `requirements.txt` con el siguiente contenido (o similar, basado en tus importaciones exactas):
    ```
    dash
    dash-bootstrap-components
    plotly
    numpy
    scikit-learn
    pandas # Usado para la exportación a CSV en app_dash.py
    Pillow # Aunque la GUI principal es Dash, puede ser útil para otras cosas o si se reintroduce alguna imagen
    ```
    Luego, instala las dependencias:
    ```bash
    pip install -r requirements.txt
    ```

## Cómo Ejecutar la Aplicación

1.  Navega al directorio donde se encuentra `app_dash.py` (probablemente `src/`).
2.  Ejecuta el siguiente comando en tu terminal:
    ```bash
    python app_dash.py
    ```
3.  Abre tu navegador web y ve a la dirección que se muestra en la consola (normalmente `http://127.0.0.1:8050/`).

## Uso Básico

1.  **Cargar Archivos:** Usa el área de "Drag and Drop" o el botón "Click to Select Files" en la barra lateral para subir tus archivos `.wrl`.
2.  **Visualización:** Los gráficos se actualizarán automáticamente:
    * **Izquierda:** Visualización 3D de las fibras. Usa el menú desplegable arriba de este gráfico para mostrar/ocultar los vectores directores.
    * **Derecha Arriba:** Esfera 3D mostrando la dirección general promedio con dos flechas opuestas.
    * **Derecha Abajo:** Mapa polar mostrando la distribución de las orientaciones individuales (círculos de colores) y la promedio (estrella negra).
3.  **Leyenda de Fibras:** En la barra lateral, aparecerá una lista de las fibras cargadas. Haz clic en el icono del ojo junto a cada nombre para mostrar u ocultar la fibra en la visualización 3D principal. Usa los botones "Select All" / "Unselect All" para controlar todas a la vez.
4.  **Resultados Numéricos:** A la derecha de los gráficos, se mostrarán los detalles del vector director promedio (componentes y ángulos).
5.  **Exportar Datos:** Usa el menú desplegable "Export Results" en la barra lateral para descargar los datos en formato CSV o JSON.

## Posibles Mejoras Futuras

* Implementación de métricas cuantitativas de dispersión (ej. Anisotropía Fraccional del tensor de estructura promedio).
* Opciones de personalización de colores y apariencia de los gráficos desde la interfaz.
* Funcionalidad de clustering para agrupar fibras con orientaciones similares.
* Optimización del rendimiento para conjuntos de datos muy grandes.
* Mejoras adicionales en la interfaz de usuario para una experiencia aún más pulida.

---
*Este README describe la versión de la aplicación basada en Dash.*