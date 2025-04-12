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
    # Flatten segments into a single list of points
    all_points = [point for segment in segments for point in segment]

    # Need at least two points for PCA
    if not all_points or len(all_points) < 2:
        print("Error: Need at least two points in total for PCA.")
        return None

    try:
        points_array = np.array(all_points)
        mean_point = np.mean(points_array, axis=0)

        # Center the data
        centered_points = points_array - mean_point

        # Perform PCA
        pca = PCA(n_components=1)
        pca.fit(centered_points)
        direction_vector = pca.components_[0]

        # Normalize the direction vector
        norm = np.linalg.norm(direction_vector)
        if norm < 1e-9: # Avoid division by zero if vector is tiny
                print("Warning: Direction vector norm is close to zero.")
                return None # Cannot determine direction reliably

        direction_vector = direction_vector / norm

        return {
            'mean_point': mean_point,
            'direction_vector': direction_vector,
            'all_points': points_array # Return all points for range calculations later
        }
    except Exception as e:
        print(f"An error occurred during PCA calculation: {e}")
        return None # Indicate failure

def align_vectors(vectors):
    """
    Aligns a list of vectors to point roughly in the same direction
    based on the direction of the first vector.

    Args:
        vectors (list): A list of numpy arrays representing direction vectors.

    Returns:
        list: A list of aligned numpy arrays. Returns empty list if input is empty.
    """
    # Filter out None values and ensure they are numpy arrays
    valid_vectors = [np.array(v) for v in vectors if v is not None and hasattr(v, '__len__') and len(v) > 0]

    if not valid_vectors:
        return [] # Return empty list if no valid vectors

    reference_vector = valid_vectors[0]
    aligned_vectors = [reference_vector]

    for v in valid_vectors[1:]:
        # Check dot product; if negative, flip the vector
        if np.dot(v, reference_vector) < 0:
            aligned_vectors.append(-v)
        else:
            aligned_vectors.append(v)
    return aligned_vectors
