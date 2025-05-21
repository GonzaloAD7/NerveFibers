import numpy as np
from sklearn.decomposition import PCA

def calculate_3d_line_properties(segments):
    """
    Calculates the principal direction vector and mean point for a fiber's segments.

    Args:
        segments (list): A list of lists of [x, y, z] coordinates for a fiber.

    Returns:
        dict: Containing 'mean_point', 'direction_vector', 'all_points',
              or None if calculation fails (e.g., not enough points).
    """
    all_points = [point for segment in segments for point in segment]
    if not all_points or len(all_points) < 2:
        print("Error: Need at least two points in total for PCA.")
        return None
    try:
        points_array = np.array(all_points)
        mean_point = np.mean(points_array, axis=0)
        centered_points = points_array - mean_point
        pca = PCA(n_components=1)
        pca.fit(centered_points)
        direction_vector = pca.components_[0]
        norm = np.linalg.norm(direction_vector)
        if norm < 1e-9:
             print("Warning: Direction vector norm is close to zero for an individual fiber.")
             return None
        direction_vector = direction_vector / norm
        return {
            'mean_point': mean_point,
            'direction_vector': direction_vector,
            'all_points': points_array
        }
    except Exception as e:
        print(f"An error occurred during PCA calculation for an individual fiber: {e}")
        return None

def calculate_vector_angles(direction_vector):
    """
    Calculates the angles (in degrees) a 3D vector makes with the positive X, Y, Z axes.
    Args:
        direction_vector (np.array): A normalized 3D direction vector.
    Returns:
        dict: Angles {'x': angle_x, 'y': angle_y, 'z': angle_z} in degrees, or None.
    """
    if direction_vector is None or direction_vector.shape != (3,):
        return None
    try:
        norm = np.linalg.norm(direction_vector)
        if norm < 1e-9: return {'x': 90.0, 'y': 90.0, 'z': 90.0}
        unit_vector = direction_vector / norm # Should already be unit vector
        # Ensure components are within arccos domain
        clamped_vector = np.clip(unit_vector, -1.0, 1.0)
        angles_rad = np.arccos(clamped_vector)
        angles_deg = np.degrees(angles_rad)
        return {'x': angles_deg[0], 'y': angles_deg[1], 'z': angles_deg[2]}
    except Exception as e:
        print(f"Error calculating angles: {e}")
        return None

def calculate_robust_overall_direction(individual_vectors_list):
    """
    Calculates a robust overall average direction from a list of individual 3D vectors
    using the structure tensor method and ensures consistent sign.

    Args:
        individual_vectors_list (list): A list of numpy arrays, where each array is a
                                        normalized 3D direction vector.

    Returns:
        np.array: The normalized 3D overall direction vector, or None if calculation fails.
    """
    if not individual_vectors_list:
        print("Warning: No individual vectors provided to calculate overall direction.")
        return None

    valid_vectors = [np.array(v) for v in individual_vectors_list if v is not None and hasattr(v, 'shape') and v.shape == (3,)]
    if not valid_vectors:
        print("Warning: No valid individual vectors found after filtering.")
        return None

    sum_of_outer_products = np.zeros((3, 3))
    for v in valid_vectors:
        sum_of_outer_products += np.outer(v, v)

    if len(valid_vectors) == 0: # Should be caught by 'if not valid_vectors'
        return None
    structure_tensor_avg = sum_of_outer_products / len(valid_vectors)

    try:
        eigenvalues, eigenvectors = np.linalg.eig(structure_tensor_avg)
    except np.linalg.LinAlgError as e:
        print(f"Error during eigenvalue decomposition: {e}")
        return None

    principal_direction_vector = eigenvectors[:, np.argmax(eigenvalues)]

    # --- Ensure consistent sign for the principal direction vector ---
    # Calculate the simple average of the (already unit) valid vectors to get a sense of general direction
    # This simple average might suffer from cancellation if vectors are not pre-aligned,
    # but it's good enough as a reference for flipping the eigenvector.
    if valid_vectors:
        simple_mean_of_valid_vectors = np.mean(valid_vectors, axis=0)
        # If the principal direction from eigendecomposition is roughly opposite
        # to the simple mean, flip it.
        if np.dot(principal_direction_vector, simple_mean_of_valid_vectors) < 0:
            principal_direction_vector = -principal_direction_vector

    norm = np.linalg.norm(principal_direction_vector)
    if norm < 1e-9:
        print("Warning: Principal direction vector norm is close to zero after eigendecomposition and sign check.")
        return None

    return principal_direction_vector / norm

