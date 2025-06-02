import pytest
import numpy as np
import os
import tempfile

# Asumiendo que los módulos están en el mismo directorio o en el PYTHONPATH
import analysis
import file_parser
import visualization # Para probar funciones auxiliares de visualización

# --- Fixtures y Funciones de Ayuda para Pruebas (sin cambios respecto a la versión anterior) ---

@pytest.fixture
def temp_wrl_file_manager(tmp_path):
    created_files = []
    def _save_temp_wrl(content, filename_prefix="synthetic_fiber"):
        file_path = tmp_path / f"{filename_prefix}_{len(created_files)}.wrl"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        created_files.append(file_path)
        return str(file_path)
    yield _save_temp_wrl

def create_simple_wrl_content(p1, p2, filename_comment="synthetic_fiber"):
    p1_f = [float(c) for c in p1]; p2_f = [float(c) for c in p2]
    return f"""#VRML V2.0 utf8\n# {filename_comment}\nShape {{ geometry IndexedLineSet {{
        coord Coordinate {{ point [ {p1_f[0]:.6f} {p1_f[1]:.6f} {p1_f[2]:.6f}, {p2_f[0]:.6f} {p2_f[1]:.6f} {p2_f[2]:.6f} ] }}
        coordIndex [ 0, 1, -1 ] }} }}"""

def create_ramified_wrl_content(points_list, coord_indices_list, filename_comment="ramified_fiber"):
    points_str = ",\n                ".join([f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in points_list])
    coord_indices_str = ", ".join(map(str, coord_indices_list))
    return f"""#VRML V2.0 utf8\n# {filename_comment}\nShape {{ geometry IndexedLineSet {{
        coord Coordinate {{ point [ {points_str} ] }}
        coordIndex [ {coord_indices_str} ] }} }}"""

def angular_similarity(v1, v2, tolerance_degrees=1.0):
    if v1 is None or v2 is None: return False
    norm_v1 = np.linalg.norm(v1); norm_v2 = np.linalg.norm(v2)
    if norm_v1 < 1e-9 or norm_v2 < 1e-9: return norm_v1 < 1e-9 and norm_v2 < 1e-9
    v1_u = v1 / norm_v1; v2_u = v2 / norm_v2
    dot_product = np.clip(np.dot(v1_u, v2_u), -1.0, 1.0) # Clip for numerical stability
    # Check if vectors are nearly parallel (dot product close to 1 or -1)
    return abs(abs(dot_product) - 1.0) < (1.0 - np.cos(np.radians(tolerance_degrees)))


# --- Pruebas para file_parser.py ---
class TestFileParser:
    # (Manteniendo las pruebas anteriores para file_parser, se pueden añadir más variaciones de WRL malformados)
    def test_parse_simple_line(self, temp_wrl_file_manager): # 1 test
        p1, p2 = [0,0,0], [1,0,0]
        content = create_simple_wrl_content(p1, p2)
        file_path = temp_wrl_file_manager(content)
        segments = file_parser.parse_wrl(file_path)
        assert segments is not None; assert len(segments) == 1
        np.testing.assert_array_almost_equal(segments[0][0], p1)
        np.testing.assert_array_almost_equal(segments[0][1], p2)

    def test_parse_ramified_structure(self, temp_wrl_file_manager): # 1 test
        points = [[0,0,0], [1,0,0], [1,1,0], [0,1,0]]
        coord_indices = [0, 1, -1, 1, 2, -1, 0, 3, -1]
        content = create_ramified_wrl_content(points, coord_indices)
        file_path = temp_wrl_file_manager(content)
        segments = file_parser.parse_wrl(file_path)
        assert segments is not None; assert len(segments) == 3
        np.testing.assert_array_almost_equal(segments[0], [points[0], points[1]])

    def test_parse_empty_or_no_ils(self, temp_wrl_file_manager): # 2 tests
        assert file_parser.parse_wrl(temp_wrl_file_manager("#VRML V2.0 utf8\n# Empty", "empty")) is None
        assert file_parser.parse_wrl(temp_wrl_file_manager("#VRML V2.0 utf8\nShape { geometry Sphere {} }", "no_ils")) is None

    @pytest.mark.parametrize("test_id, wrl_content_str_template, expected_is_none", [
        ("non_numeric_point", "Shape{{geometry IndexedLineSet{{coord Coordinate{{point[0 0 0, 1 1 a]}}coordIndex[0,1,-1]}}}}", True),
        ("non_triplet_point", "Shape{{geometry IndexedLineSet{{coord Coordinate{{point[0 0 0, 1 1]}}coordIndex[0,1,-1]}}}}", True),
        ("non_numeric_coordindex", "Shape{{geometry IndexedLineSet{{coord Coordinate{{point[0 0 0, 1 1 1]}}coordIndex[0,b,-1]}}}}", True),
        ("coordindex_oor", "Shape{{geometry IndexedLineSet{{coord Coordinate{{point[0 0 0, 1 1 1]}}coordIndex[0,5,-1]}}}}", True), # Assumes parser returns None or empty
        ("no_coord_node", "Shape{{geometry IndexedLineSet{{coordIndex[0,1,-1]}}}}", True),
        ("no_coordindex_node", "Shape{{geometry IndexedLineSet{{coord Coordinate{{point[0 0 0, 1 1 1]}}}}}}", True),
        ("incomplete_block", "Shape{{geometry IndexedLineSet{{coord Coordinate{{point[0 0 0, 1 1 1]}}coordIndex[0,1,-1]}}", True), # Missing closing brace for Shape
        ("multiple_ils_one_bad", "Shape{{geometry IndexedLineSet{{coord Coordinate{{point[0 0 0, 1 1 a]}}coordIndex[0,1,-1]}}}} Shape{{geometry IndexedLineSet{{coord Coordinate{{point[0 0 0, 1 1 1]}}coordIndex[0,1,-1]}}}}", True), # If one bad ILS makes the whole file parse fail
    ]) # 8 tests
    def test_parse_malformed_wrl(self, test_id, wrl_content_str_template, expected_is_none, temp_wrl_file_manager):
        content = f"#VRML V2.0 utf8\n{wrl_content_str_template}"
        file_path = temp_wrl_file_manager(content, test_id)
        result = file_parser.parse_wrl(file_path)
        if expected_is_none:
            assert result is None or len(result) == 0, f"Test {test_id} should have failed parsing or returned no segments."
        else: # Not used in this set, but for completeness
            assert result is not None and len(result) > 0

    def test_parse_wrl_with_multiple_indexedlinesets(self, temp_wrl_file_manager): # 1 test
        content = """#VRML V2.0 utf8
Shape { geometry IndexedLineSet { coord Coordinate { point [0 0 0, 1 0 0] } coordIndex [0 1 -1] }}
Shape { geometry IndexedLineSet { coord Coordinate { point [0 1 0, 1 1 0] } coordIndex [0 1 -1] }}"""
        file_path = temp_wrl_file_manager(content)
        segments = file_parser.parse_wrl(file_path)
        assert segments is not None
        assert len(segments) == 2
        np.testing.assert_array_almost_equal(segments[0], [[0,0,0],[1,0,0]])
        np.testing.assert_array_almost_equal(segments[1], [[0,1,0],[1,1,0]])

# --- Pruebas para analysis.py ---
class TestAnalysis:
    @pytest.mark.parametrize("test_name, segments_data, expected_vec_approx", [ # 10 tests
        ("X-Axis", [[[0,0,0],[10,0,0]]], np.array([1,0,0])),
        ("Y-Axis", [[[0,0,0],[0,10,0]]], np.array([0,1,0])),
        ("Z-Axis", [[[0,0,0],[0,0,10]]], np.array([0,0,1])),
        ("Neg-X-Axis", [[[0,0,0],[-10,0,0]]], np.array([-1,0,0])),
        ("XY-Diag", [[[0,0,0],[5,5,0]]], np.array([1,1,0])),
        ("XYZ-Diag", [[[0,0,0],[3,3,3]]], np.array([1,1,1])),
        ("Shifted-X-Axis", [[[1,1,1],[11,1,1]]], np.array([1,0,0])),
        ("MultiSegment-Collinear-X", [[[0,0,0],[1,0,0]],[[1,0,0],[2,0,0]],[[2,0,0],[3,0,0]]], np.array([1,0,0])),
        ("SlightlyNoisy-X", [[[0,0,0],[1,0.1,0]],[[1,0.1,0],[2,-0.1,0.05]],[[2,-0.1,0.05],[3,0,0]]], np.array([1,0,0])), # Expected is still mainly X
        ("ManyPoints-Y", [[[0,i,0],[0,i+1,0]] for i in range(50)], np.array([0,1,0])),
    ])
    def test_calculate_3d_line_properties_orientations(self, test_name, segments_data, expected_vec_approx):
        segments_for_func = [[np.array(p1), np.array(p2)] for p1, p2 in segments_data]
        properties = analysis.calculate_3d_line_properties(segments_for_func)
        assert properties is not None, f"{test_name}: Properties should not be None"
        calculated_vec = properties['direction_vector']
        expected_vec_norm = expected_vec_approx / np.linalg.norm(expected_vec_approx)
        assert angular_similarity(calculated_vec, expected_vec_norm, tolerance_degrees=5.0 if "Noisy" in test_name else 1.0), \
            f"{test_name}: Calculated {calculated_vec} vs Expected {expected_vec_norm}"

    def test_calculate_3d_line_properties_edge_cases(self): # 3 tests
        assert analysis.calculate_3d_line_properties([]) is None, "Empty segments list"
        assert analysis.calculate_3d_line_properties([[[0,0,0],[0,0,0]]]) is None, "Identical points"
        # Test with only one segment but two distinct points
        props_two_points = analysis.calculate_3d_line_properties([[[0,0,0],[1,0,0]]])
        assert props_two_points is not None, "Two distinct points should yield properties"
        assert angular_similarity(props_two_points['direction_vector'], np.array([1,0,0]))

    @pytest.mark.parametrize("test_name, vecs_in, expected_overall_approx", [ # 10 tests
        ("Single-X", [np.array([1,0,0])], np.array([1,0,0])),
        ("Parallel-X", [np.array([1,0,0]), np.array([1,0,0]), np.array([1,0,0])], np.array([1,0,0])),
        ("Opposite-X", [np.array([1,0,0]), np.array([-1,0,0])], np.array([1,0,0])), # Sign should be consistent
        ("Dominant-X", [np.array([1,0,0]), np.array([1,0,0]), np.array([0,1,0])], np.array([1,0,0])),
        ("Dominant-Y", [np.array([0,1,0]), np.array([0,1,0]), np.array([1,0,0])], np.array([0,1,0])),
        ("XY-Plane-Avg-XY", [np.array([1,0,0]), np.array([0,1,0])], np.array([1,1,0])), # Degenerate case, should use simple mean
        ("XYZ-Isotropic-Like", [np.array([1,0,0]), np.array([0,1,0]), np.array([0,0,1])], None), # Result might be unstable, test it doesn't fail. Expecting one of the axes or a mix. Forcing None if too ambiguous for this test.
        ("Many-Aligned-X", [np.array([1,0,0])]*10 + [np.array([0.9,0.1,0.1])], np.array([1,0,0])),
        ("Many-Opposite-X", [np.array([1,0,0])]*5 + [np.array([-1,0,0])]*5, np.array([1,0,0])),
        ("With-Nones", [np.array([1,0,0]), None, np.array([0,1,0]), None], np.array([1,1,0])),
    ])
    def test_calculate_robust_overall_direction(self, test_name, vecs_in, expected_overall_approx):
        print(f"Testing Overall: {test_name}")
        overall = analysis.calculate_robust_overall_direction(vecs_in)
        if expected_overall_approx is None: # For cases like XYZ-Isotropic where output is hard to pin down
            assert overall is not None, "Overall direction calculation failed for presumably valid input"
            assert abs(np.linalg.norm(overall) - 1.0) < 1e-6, "Overall direction should be unit vector"
        else:
            assert overall is not None, f"{test_name}: Overall direction should not be None"
            expected_norm = expected_overall_approx / np.linalg.norm(expected_overall_approx)
            assert angular_similarity(overall, expected_norm, tolerance_degrees=1.0), \
                f"{test_name}: Calculated {overall} vs Expected {expected_norm}"
    
    def test_robust_overall_direction_empty_and_all_nones(self): # 2 tests
        assert analysis.calculate_robust_overall_direction([]) is None
        assert analysis.calculate_robust_overall_direction([None, None]) is None

    @pytest.mark.parametrize("vec_in, expected_angles_approx", [ # 10 tests
        (np.array([1,0,0]), {'x':0, 'y':90, 'z':90}), (np.array([0,1,0]), {'x':90, 'y':0, 'z':90}),
        (np.array([0,0,1]), {'x':90, 'y':90, 'z':0}), (np.array([-1,0,0]), {'x':180, 'y':90, 'z':90}),
        (np.array([0,-1,0]), {'x':90, 'y':180, 'z':90}), (np.array([0,0,-1]), {'x':90, 'y':90, 'z':180}),
        (np.array([1,1,0]), {'x':45, 'y':45, 'z':90}), (np.array([1,1,1]), {'x':54.7356, 'y':54.7356, 'z':54.7356}),
        (np.array([0,0,0]), {'x':90, 'y':90, 'z':90}), (np.array([-1,-1,-1]), {'x':125.264, 'y':125.264, 'z':125.264}),
    ])
    def test_calculate_vector_angles(self, vec_in, expected_angles_approx):
        angles = analysis.calculate_vector_angles(vec_in)
        assert angles is not None; 
        for axis in ['x', 'y', 'z']: assert abs(angles[axis] - expected_angles_approx[axis]) < 0.001

    def test_calculate_vector_angles_invalid_input(self): # 2 tests
        assert analysis.calculate_vector_angles(None) is None
        assert analysis.calculate_vector_angles(np.array([1,2])) is None

# --- Pruebas para funciones auxiliares de visualization.py ---
class TestVisualizationHelpers:
    @pytest.mark.parametrize("vector_in, expected_r, expected_theta_deg", [ # 12 tests
        (np.array([0,0,1]), 0, 0), (np.array([0,0,-1]), 0, 0),
        (np.array([1,0,0]), 1, 0), (np.array([0,1,0]), 1, 90),
        (np.array([-1,0,0]), 1, 180), (np.array([0,-1,0]), 1, 270),
        (np.array([1,1,0]) / np.sqrt(2), 1, 45), (np.array([-1,1,0]) / np.sqrt(2), 1, 135),
        (np.array([-1,-1,0]) / np.sqrt(2), 1, 225), (np.array([1,-1,0]) / np.sqrt(2), 1, 315),
        (np.array([1,0,1]) / np.sqrt(2), np.sin(np.pi/4), 0),
        (np.array([1,0,-1]) / np.sqrt(2), np.sin(np.pi/4), 180), # CORREGIDO: Z<0, vec inv. to [-0.7,0,0.7], X neg, so phi=180
    ])
    def test_vector_to_polar_coords(self, vector_in, expected_r, expected_theta_deg):
        r, theta = visualization.vector_to_polar_coords(vector_in)
        assert r is not None and theta is not None
        assert abs(r - expected_r) < 1e-6
        assert abs(theta - expected_theta_deg) < 1e-6, f"Theta: calc {theta}, exp {expected_theta_deg}"

    def test_vector_to_polar_coords_edge_cases(self): # 3 tests
        r0, t0 = visualization.vector_to_polar_coords(np.array([0,0,0])); assert r0 == 0 and t0 == 0
        r_none, t_none = visualization.vector_to_polar_coords(None); assert r_none is None and t_none is None
        r_shape, t_shape = visualization.vector_to_polar_coords(np.array([1,2])); assert r_shape is None and t_shape is None

    @pytest.mark.parametrize("hex_in, factor, expected_hex_out", [ # 10 tests
        ("#FF0000", 0.5, "#7f0000"), ("#00FF00", 1.5, "#00ff00"),
        ("#0000FF", 0.7, "#0000b2"), ("#102030", 2.0, "#204060"),
        ("#FFFFFF", 0.1, "#191919"), ("#000000", 5.0, "#000000"),
        ("#123456", 1.0, "#123456"), 
        ("#ABCDEF", 0.8, "#88a4bf"), # CORREGIDO
        ("#abcdef", 1.2, "#cdf6ff"), # CORREGIDO
        ("FF0000", 0.5, "#7f0000"), # No hash prefix
    ])
    def test_adjust_color_brightness(self, hex_in, factor, expected_hex_out):
        assert visualization.adjust_color_brightness(hex_in, factor) == expected_hex_out

    def test_adjust_color_brightness_invalid(self): # 2 tests
        assert visualization.adjust_color_brightness("invalid", 0.5) == "#CCCCCC"
        assert visualization.adjust_color_brightness("#123", 0.5) == "#CCCCCC"
