import pytest
import numpy as np
import os
import tempfile

# Asumiendo que los módulos están en el mismo directorio o en el PYTHONPATH
# Si ejecutas pytest desde el directorio raíz del proyecto y tus módulos están en 'src':
# from src import analysis, file_parser, visualization
import analysis
import file_parser
import visualization # Para probar funciones auxiliares de visualización

# --- Fixtures y Funciones de Ayuda para Pruebas ---

@pytest.fixture
def temp_wrl_file_manager(tmp_path):
    """
    Fixture para crear y limpiar archivos WRL temporales.
    tmp_path es una fixture de pytest que proporciona un directorio temporal.
    """
    created_files = []
    def _save_temp_wrl(content, filename_prefix="synthetic_fiber"):
        file_path = tmp_path / f"{filename_prefix}_{len(created_files)}.wrl"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        created_files.append(file_path)
        return str(file_path)
    yield _save_temp_wrl
    # tmp_path se limpia automáticamente por pytest

def create_simple_wrl_content(p1, p2, filename_comment="synthetic_fiber"):
    """Crea contenido WRL para una línea simple entre dos puntos."""
    p1_f = [float(c) for c in p1]
    p2_f = [float(c) for c in p2]
    return f"""#VRML V2.0 utf8
# {filename_comment}
Shape {{
    geometry IndexedLineSet {{
        coord Coordinate {{
            point [ {p1_f[0]:.6f} {p1_f[1]:.6f} {p1_f[2]:.6f}, {p2_f[0]:.6f} {p2_f[1]:.6f} {p2_f[2]:.6f} ]
        }}
        coordIndex [ 0, 1, -1 ]
    }}
}}"""

def create_ramified_wrl_content(points_list, coord_indices_list, filename_comment="ramified_fiber"):
    """Crea contenido WRL para una estructura más compleja con coordIndex explícito."""
    points_str = ",\n                ".join([f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in points_list])
    coord_indices_str = ", ".join(map(str, coord_indices_list))
    return f"""#VRML V2.0 utf8
# {filename_comment}
Shape {{
    geometry IndexedLineSet {{
        coord Coordinate {{
            point [
                {points_str}
            ]
        }}
        coordIndex [ {coord_indices_str} ]
    }}
}}"""

def angular_similarity(v1, v2, tolerance_degrees=1.0):
    """
    Comprueba si dos vectores son colineales (misma línea de orientación)
    dentro de una tolerancia angular. Maneja posibles vectores nulos.
    """
    if v1 is None or v2 is None:
        return False # O True si se espera que ambos sean None, depende del test
    
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)

    if norm_v1 < 1e-9 or norm_v2 < 1e-9: # Si alguno es vector cero
        return norm_v1 < 1e-9 and norm_v2 < 1e-9 # Ambos deben ser cero para ser "similares"

    v1_u = v1 / norm_v1
    v2_u = v2 / norm_v2
    dot_product = np.dot(v1_u, v2_u)
    # El coseno del ángulo entre ellos debe ser cercano a 1 o -1
    # abs(dot_product) nos da el coseno del ángulo agudo entre las líneas
    # np.cos(np.radians(tolerance_degrees)) es el coseno del ángulo de tolerancia
    # Si el ángulo es menor que la tolerancia, su coseno será mayor que el coseno de la tolerancia
    return abs(abs(dot_product) - 1.0) < (1.0 - np.cos(np.radians(tolerance_degrees)))


# --- Pruebas para file_parser.py ---

class TestFileParser:
    def test_parse_simple_line(self, temp_wrl_file_manager):
        p1, p2 = [0,0,0], [1,0,0]
        content = create_simple_wrl_content(p1, p2)
        file_path = temp_wrl_file_manager(content)
        segments = file_parser.parse_wrl(file_path)
        assert segments is not None, "El parseo no debería fallar para un WRL simple."
        assert len(segments) == 1, "Debería haber un segmento."
        np.testing.assert_array_almost_equal(segments[0][0], p1)
        np.testing.assert_array_almost_equal(segments[0][1], p2)

    def test_parse_ramified_structure(self, temp_wrl_file_manager):
        points = [[0,0,0], [1,0,0], [1,1,0], [0,1,0]] # P0, P1, P2, P3
        coord_indices = [0, 1, -1, 1, 2, -1, 0, 3, -1] # P0-P1, P1-P2, P0-P3
        content = create_ramified_wrl_content(points, coord_indices)
        file_path = temp_wrl_file_manager(content)
        segments = file_parser.parse_wrl(file_path)
        assert segments is not None
        assert len(segments) == 3
        np.testing.assert_array_almost_equal(segments[0], [points[0], points[1]])
        np.testing.assert_array_almost_equal(segments[1], [points[1], points[2]])
        np.testing.assert_array_almost_equal(segments[2], [points[0], points[3]])

    def test_parse_empty_or_no_ils(self, temp_wrl_file_manager):
        content_empty = "#VRML V2.0 utf8\n# Empty"
        file_path_empty = temp_wrl_file_manager(content_empty, "empty")
        assert file_parser.parse_wrl(file_path_empty) is None

        content_no_ils = "#VRML V2.0 utf8\nShape { geometry Sphere {} }"
        file_path_no_ils = temp_wrl_file_manager(content_no_ils, "no_ils")
        assert file_parser.parse_wrl(file_path_no_ils) is None

    def test_parse_invalid_point_data(self, temp_wrl_file_manager):
        content_non_numeric = "#VRML V2.0 utf8\nShape{geometry IndexedLineSet{coord Coordinate{point[0 0 0, 1 1 a]}coordIndex[0,1,-1]}}"
        file_path_non_numeric = temp_wrl_file_manager(content_non_numeric, "non_numeric")
        assert file_parser.parse_wrl(file_path_non_numeric) is None

        content_non_triplet = "#VRML V2.0 utf8\nShape{geometry IndexedLineSet{coord Coordinate{point[0 0 0, 1 1]}coordIndex[0,1,-1]}}"
        file_path_non_triplet = temp_wrl_file_manager(content_non_triplet, "non_triplet")
        assert file_parser.parse_wrl(file_path_non_triplet) is None

    def test_parse_invalid_coord_index(self, temp_wrl_file_manager):
        points = [[0,0,0], [1,0,0]]
        coord_indices_oor = [0, 5, -1] # Índice 5 fuera de rango
        content_oor = create_ramified_wrl_content(points, coord_indices_oor, "coord_idx_oor")
        file_path_oor = temp_wrl_file_manager(content_oor)
        segments = file_parser.parse_wrl(file_path_oor)
        assert segments is None or len(segments) == 0


# --- Pruebas para analysis.py ---

class TestAnalysis:
    # Pruebas para calculate_3d_line_properties
    @pytest.mark.parametrize("test_name, segments_data, expected_vec_approx", [
        ("X-Axis Fiber", [[[0,0,0],[10,0,0]]], np.array([1,0,0])),
        ("Y-Axis Fiber", [[[0,0,0],[0,10,0]]], np.array([0,1,0])),
        ("Z-Axis Fiber", [[[0,0,0],[0,0,10]]], np.array([0,0,1])),
        ("XY-Diagonal Fiber", [[[0,0,0],[5,5,0]]], np.array([1,1,0])),
        ("Negative Dir Fiber", [[[1,1,1],[-1,-1,-1]]], np.array([-1,-1,-1])), # PCA puede dar -v o v
        ("Collinear Points", [[[0,0,0],[1,1,1]], [[1,1,1],[2,2,2]], [[2,2,2],[3,3,3]]], np.array([1,1,1])),
    ])
    def test_calculate_3d_line_properties_basic(self, test_name, segments_data, expected_vec_approx):
        print(f"Testing: {test_name}")
        # segments_data es una lista de segmentos, donde cada segmento es [P1, P2]
        # Convertir los puntos dentro de los segmentos a np.array si no lo son ya
        segments_for_func = [[np.array(p1), np.array(p2)] for p1, p2 in segments_data]

        properties = analysis.calculate_3d_line_properties(segments_for_func)
        assert properties is not None, f"{test_name}: Properties should not be None"
        assert 'direction_vector' in properties, f"{test_name}: direction_vector missing"
        
        calculated_vec = properties['direction_vector']
        # expected_vec_approx ya es un np.array
        expected_vec_norm = expected_vec_approx / np.linalg.norm(expected_vec_approx)
        
        assert angular_similarity(calculated_vec, expected_vec_norm, tolerance_degrees=1.0), \
            f"{test_name}: Calculated vector {calculated_vec} not similar to expected {expected_vec_norm}. Angular diff might be too high."

    def test_calculate_3d_line_properties_insufficient_points(self):
        assert analysis.calculate_3d_line_properties([]) is None # Lista de segmentos vacía
        segments_one_segment_one_point = [[[0,0,0],[0,0,0]]] # Dos puntos idénticos
        props = analysis.calculate_3d_line_properties(segments_one_segment_one_point)
        assert props is None, "PCA con puntos idénticos (o varianza cero) debería resultar en None debido a la nueva comprobación."


    # Pruebas para calculate_robust_overall_direction (sin cambios en esta sección)
    def test_robust_overall_direction_single_fiber(self):
        vec = np.array([1,0,0])
        overall = analysis.calculate_robust_overall_direction([vec])
        assert overall is not None
        assert angular_similarity(overall, vec)

    def test_robust_overall_direction_parallel_fibers(self):
        vecs = [np.array([1,0,0]), np.array([1,0,0]), np.array([0.9, 0.1, 0])]
        expected = np.array([1,0,0])
        overall = analysis.calculate_robust_overall_direction(vecs)
        assert overall is not None
        assert angular_similarity(overall, expected, tolerance_degrees=5.0)

    def test_robust_overall_direction_opposite_fibers(self):
        vecs = [np.array([1,0,0]), np.array([-1,0,0])]
        expected = np.array([1,0,0])
        overall = analysis.calculate_robust_overall_direction(vecs)
        assert overall is not None
        assert angular_similarity(overall, expected)

    def test_robust_overall_direction_mixed_dominant_x(self):
        vecs = [np.array([1,0,0]), np.array([1,0,0]), np.array([0,1,0])]
        expected = np.array([1,0,0])
        overall = analysis.calculate_robust_overall_direction(vecs)
        assert overall is not None
        assert angular_similarity(overall, expected)

    def test_robust_overall_direction_orthogonal_mix(self):
        vecs = [np.array([1,0,0]), np.array([0,1,0]), np.array([0,0,1])]
        overall = analysis.calculate_robust_overall_direction(vecs)
        assert overall is not None
        assert abs(np.linalg.norm(overall) - 1.0) < 1e-6

    def test_robust_overall_direction_empty_list(self):
        assert analysis.calculate_robust_overall_direction([]) is None

    def test_robust_overall_direction_with_nones(self):
        vecs = [np.array([1,0,0]), None, np.array([0,1,0])]
        overall = analysis.calculate_robust_overall_direction(vecs)
        assert overall is not None
        expected = np.array([1,1,0])
        assert angular_similarity(overall, expected / np.linalg.norm(expected))


    # Pruebas para calculate_vector_angles (sin cambios en esta sección)
    @pytest.mark.parametrize("vec_in, expected_angles_approx", [
        (np.array([1,0,0]), {'x':0, 'y':90, 'z':90}),
        (np.array([0,1,0]), {'x':90, 'y':0, 'z':90}),
        (np.array([0,0,1]), {'x':90, 'y':90, 'z':0}),
        (np.array([-1,0,0]), {'x':180, 'y':90, 'z':90}),
        (np.array([1,1,0]), {'x':45, 'y':45, 'z':90}),
        (np.array([1,1,1]), {'x':54.7356, 'y':54.7356, 'z':54.7356}),
        (np.array([0,0,0]), {'x':90, 'y':90, 'z':90}),
    ])
    def test_calculate_vector_angles(self, vec_in, expected_angles_approx):
        angles = analysis.calculate_vector_angles(vec_in)
        assert angles is not None
        for axis in ['x', 'y', 'z']:
            assert abs(angles[axis] - expected_angles_approx[axis]) < 0.001

    def test_calculate_vector_angles_invalid_input(self):
        assert analysis.calculate_vector_angles(None) is None
        assert analysis.calculate_vector_angles(np.array([1,2])) is None


# --- Pruebas para funciones auxiliares de visualization.py ---

class TestVisualizationHelpers:
    @pytest.mark.parametrize("vector_in, expected_r, expected_theta_deg", [
        (np.array([0,0,1]), 0, 0),
        (np.array([0,0,-1]), 0, 0),
        (np.array([1,0,0]), 1, 0),
        (np.array([0,1,0]), 1, 90),
        (np.array([-1,0,0]), 1, 180),
        (np.array([0,-1,0]), 1, 270),
        (np.array([1,1,0]) / np.sqrt(2), 1, 45),
        (np.array([1,0,1]) / np.sqrt(2), np.sin(np.pi/4), 0),
        (np.array([1,0,-1]) / np.sqrt(2), np.sin(np.pi/4), 180), # CORREGIDO expected_theta_deg
    ])
    def test_vector_to_polar_coords(self, vector_in, expected_r, expected_theta_deg):
        r, theta = visualization.vector_to_polar_coords(vector_in)
        assert r is not None and theta is not None, "La función no debería devolver None para entradas válidas."
        assert abs(r - expected_r) < 1e-6
        assert abs(theta - expected_theta_deg) < 1e-6, f"Theta: calc {theta}, exp {expected_theta_deg}"

    def test_vector_to_polar_coords_zero_vector(self):
        r, theta = visualization.vector_to_polar_coords(np.array([0,0,0]))
        assert r == 0
        assert theta == 0

    def test_vector_to_polar_coords_invalid_input(self):
        r_none, theta_none = visualization.vector_to_polar_coords(None)
        assert r_none is None and theta_none is None
        r_shape, theta_shape = visualization.vector_to_polar_coords(np.array([1,2]))
        assert r_shape is None and theta_shape is None


    @pytest.mark.parametrize("hex_in, factor, expected_hex_out", [
        ("#FF0000", 0.5, "#7f0000"),
        ("#00FF00", 1.5, "#00ff00"),
        ("#0000FF", 0.7, "#0000b2"),
        ("#102030", 2.0, "#204060"),
        ("#FFFFFF", 0.1, "#191919"),
        ("#000000", 5.0, "#000000"),
        ("#123456", 1.0, "#123456"),
    ])
    def test_adjust_color_brightness(self, hex_in, factor, expected_hex_out):
        assert visualization.adjust_color_brightness(hex_in, factor) == expected_hex_out

    def test_adjust_color_brightness_invalid(self):
        assert visualization.adjust_color_brightness("invalid", 0.5) == "#CCCCCC"
        assert visualization.adjust_color_brightness("#123", 0.5) == "#CCCCCC"
