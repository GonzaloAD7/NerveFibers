import numpy as np
from sklearn.decomposition import PCA

def calculate_3d_line_properties(segments):
    """
    Calculates the principal direction vector and mean point for a fiber's segments.

    Args:
        segments (list): A list of lists of [x, y, z] coordinates for a fiber.
                         Each inner list is a segment [[x1,y1,z1], [x2,y2,z2]].

    Returns:
        dict: Containing 'mean_point', 'direction_vector', 'all_points',
              or None if calculation fails (e.g., not enough points or no variance).
    """
    all_points = [point for segment in segments for point in segment]
    if not all_points or len(all_points) < 2:
        # print("Error: Need at least two points in total for PCA.") # Comentado para reducir ruido en tests
        return None
    try:
        points_array = np.array(all_points)
        if points_array.ndim != 2 or points_array.shape[1] != 3:
            # print(f"Error: points_array has incorrect shape: {points_array.shape}. Expected (n_points, 3).")
            return None

        mean_point = np.mean(points_array, axis=0)
        centered_points = points_array - mean_point

        if np.allclose(centered_points, 0):
            # print("Warning: All points are identical after centering. Cannot determine a unique direction.")
            return None

        pca = PCA(n_components=1)
        pca.fit(centered_points)
        
        if pca.explained_variance_ratio_[0] < 1e-9:
            # print("Warning: PCA found negligible variance. Cannot determine a unique direction.")
            return None

        direction_vector = pca.components_[0]
        norm = np.linalg.norm(direction_vector)

        if norm < 1e-9:
             # print("Warning: Direction vector norm is close to zero for an individual fiber.")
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
    if direction_vector is None or not isinstance(direction_vector, np.ndarray) or direction_vector.shape != (3,):
        return None
    try:
        norm = np.linalg.norm(direction_vector)
        if norm < 1e-9: return {'x': 90.0, 'y': 90.0, 'z': 90.0}
        unit_vector = direction_vector / norm 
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
    Handles degenerate cases where lambda1 ~ lambda2 by using the simple mean.

    Args:
        individual_vectors_list (list): A list of numpy arrays, where each array is a
                                        normalized 3D direction vector.

    Returns:
        np.array: The normalized 3D overall direction vector, or None if calculation fails.
    """
    if not individual_vectors_list:
        # print("Warning: No individual vectors provided to calculate overall direction.")
        return None

    valid_vectors = [np.array(v) for v in individual_vectors_list if v is not None and hasattr(v, 'shape') and v.shape == (3,)]
    if not valid_vectors:
        # print("Warning: No valid individual vectors found after filtering.")
        return None

    sum_of_outer_products = np.zeros((3, 3))
    for v_idx, v_val in enumerate(valid_vectors): # Renombrado para evitar conflicto con v de create_sphere_surface
        sum_of_outer_products += np.outer(v_val, v_val)

    if len(valid_vectors) == 0: 
        return None
    structure_tensor_avg = sum_of_outer_products / len(valid_vectors)

    try:
        eigenvalues, eigenvectors = np.linalg.eig(structure_tensor_avg)
    except np.linalg.LinAlgError as e:
        print(f"Error during eigenvalue decomposition: {e}")
        return None

    # Sort eigenvalues and corresponding eigenvectors in descending order
    sorted_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[sorted_indices]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]

    lambda1 = sorted_eigenvalues[0]
    lambda2 = sorted_eigenvalues[1] if len(sorted_eigenvalues) > 1 else -1 # Handle case with only 1 eigenvalue (e.g. from 1 vector)
    
    eigenvector_for_lambda1 = sorted_eigenvectors[:, 0] 

    eigenvalue_tolerance = 1e-6 
    simple_mean_of_valid_vectors = np.mean(valid_vectors, axis=0)
    norm_simple_mean = np.linalg.norm(simple_mean_of_valid_vectors)
    
    principal_direction_vector = eigenvector_for_lambda1 # Default to eigenvector for lambda1

    if abs(lambda1 - lambda2) < eigenvalue_tolerance and norm_simple_mean > 1e-9:
        # Degenerate case (lambda1 ~ lambda2): principal direction is a plane.
        # Use the normalized simple mean as the representative direction in this plane.
        print("Info: Degenerate eigenvalues (lambda1 ~ lambda2), using simple mean for overall direction orientation.")
        principal_direction_vector = simple_mean_of_valid_vectors / norm_simple_mean
    else:
        # Standard case: lambda1 is dominant, or simple_mean is zero (unlikely if valid_vectors exist),
        # or lambda2 is significantly smaller.
        # Perform sign check for consistency using the simple mean as reference.
        if norm_simple_mean > 1e-9:
            if np.dot(principal_direction_vector, simple_mean_of_valid_vectors) < 0:
                principal_direction_vector = -principal_direction_vector
        elif len(valid_vectors) > 0: # Fallback if simple_mean is zero, check against first valid vector
            if np.dot(principal_direction_vector, valid_vectors[0]) < 0:
                principal_direction_vector = -principal_direction_vector
    
    norm_final_vec = np.linalg.norm(principal_direction_vector)
    if norm_final_vec < 1e-9:
        print("Warning: Final principal direction vector norm is close to zero.")
        return None

    return principal_direction_vector / norm_final_vec
