# Nerve Fiber Direction Analyzer

This project is a Python web application for analyzing and visualizing the three-dimensional orientation of nerve fibers from VRML (`.wrl`) files. The tool lets researchers load fiber datasets, compute the principal direction of each individual fiber, estimate a robust average direction for the whole set, and explore these results through an interactive graphical interface.

## Key Features

* **Multiple File Upload:** Upload and process several `.wrl` files at once through a web interface.
* **VRML File Parsing:** Accurate extraction of fiber geometry (line segments) by interpreting `IndexedLineSet`, `Coordinate` and `coordIndex` nodes, including branched structures.
* **Individual Directional Analysis:**
    * Computation of the principal direction vector of each fiber using Principal Component Analysis (PCA).
    * Computation of the midpoint of each fiber.
* **Robust Average Direction Estimation:**
    * Computation of the overall average direction of the fiber set using the structure tensor method, which is insensitive to the order and sign of the individual vectors.
    * Sign adjustment of the average vector for a consistent orientation.
* **Interactive Multi-Panel Visualization (Plotly & Dash):**
    * **3D Spatial View:** 3D rendering of the fibers, with the option to overlay their individual direction vectors and the overall average vector through a dropdown menu.
    * **Overall Direction Sphere:** Visualization of the overall average direction as two opposite arrows (indicating the orientation axis) inside a 3D unit sphere, making its orientation in space easier to understand.
    * **Polar Direction Map:** 2D representation of all fiber directions (projected onto the northern hemisphere) in a polar plot. The radius indicates "horizontality" ($r=0$ for vertical, $r=1$ for horizontal) and the angle represents the azimuth (0–360°). The average direction is highlighted with a star.
* **Numerical Results Display:** Clear presentation of the components of the average direction vector and its angles with the Cartesian axes.
* **Interactive Fiber Legend:** A list of the loaded fibers with controls to selectively show or hide each fiber in the main 3D view.
* **Data Export:** Export the analysis results (individual direction vectors, angles, overall average) in CSV and JSON formats.
* **Modern Web Interface:** Built with Dash and Dash Bootstrap Components for a friendly, responsive user experience.

## Modular Architecture

The project is organized into several Python modules for better structure and maintainability:

* **`app_dash.py`:** Main script that defines and runs the Dash web application, including the interface layout and the callbacks for interactivity.
* **`file_parser.py`:** Contains the logic to read and parse `.wrl` files and extract the fiber geometry.
* **`analysis.py`:** Implements the directional analysis algorithms (PCA for individual fibers, structure tensor for the average, angle computation).
* **`visualization.py`:** Generates all the Plotly figures and prepares the data for the legend and export.
* *(Note: `gui.py` and `main.py` belong to an earlier Tkinter version and are not the main entry point of the current Dash application.)*

## Technologies Used

* **Python 3.x**
* **Dash:** Framework for building analytical web applications.
* **Plotly:** Library for creating interactive charts.
* **Dash Bootstrap Components:** For improved styling and layout of the Dash application.
* **NumPy:** For efficient numerical computation.
* **scikit-learn:** For Principal Component Analysis (PCA).
* **Pillow (PIL):** For image handling (used in the earlier Tkinter version, and potentially useful for future extensions).

## Setup and Installation

1.  **Prerequisites:**
    * Make sure you have Python 3.7 or later installed.
    * Using a virtual environment is recommended.

2.  **Clone the Repository (if applicable) or Download the Files:**
    ```bash
    # git clone [REPOSITORY_URL]
    # cd [PROJECT_NAME]
    ```

3.  **Create and Activate a Virtual Environment (Recommended):**
    ```bash
    python -m venv venv
    # On Windows:
    # venv\Scripts\activate
    # On macOS/Linux:
    # source venv/bin/activate
    ```

4.  **Install Dependencies:**
    Make sure you have a `requirements.txt` file with the following content (or similar, based on your exact imports):
    ```
    dash
    dash-bootstrap-components
    plotly
    numpy
    scikit-learn
    pandas # Used for CSV export in app_dash.py
    Pillow # Although the main GUI is Dash, it may be useful for other purposes or if an image is reintroduced
    ```
    Then install the dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Running the Application

1.  Navigate to the directory containing `app_dash.py` (probably `src/`).
2.  Run the following command in your terminal:
    ```bash
    python app_dash.py
    ```
3.  Open your web browser and go to the address shown in the console (usually `http://127.0.0.1:8050/`).

## Basic Usage

1.  **Load Files:** Use the "Drag and Drop" area or the "Click to Select Files" button in the sidebar to upload your `.wrl` files.
2.  **Visualization:** The charts update automatically:
    * **Left:** 3D view of the fibers. Use the dropdown menu above this chart to show or hide the direction vectors.
    * **Top Right:** 3D sphere showing the overall average direction with two opposite arrows.
    * **Bottom Right:** Polar map showing the distribution of individual orientations (colored circles) and the average (black star).
3.  **Fiber Legend:** A list of the loaded fibers appears in the sidebar. Click the eye icon next to each name to show or hide that fiber in the main 3D view. Use the "Select All" / "Unselect All" buttons to control all of them at once.
4.  **Numerical Results:** The details of the average direction vector (components and angles) are shown to the right of the charts.
5.  **Export Data:** Use the "Export Results" dropdown menu in the sidebar to download the data in CSV or JSON format.

## Possible Future Improvements

* Quantitative dispersion metrics (e.g. Fractional Anisotropy of the average structure tensor).
* Options to customize chart colors and appearance from the interface.
* Clustering to group fibers with similar orientations.
* Performance optimization for very large datasets.
* Further user interface improvements for an even more polished experience.

---
*This README describes the Dash-based version of the application.*
