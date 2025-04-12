import numpy as np
from sklearn.decomposition import PCA

def calculate_3d_line_slope(points):
    """
    Given a set of 3D points, returns:
    - Direction vector of the best-fit line (slope in 3D)
    - Angles (in degrees) that the line makes with each axis
    - Parametric equations of the line
    """
    
    # Convert to numpy array and center data
    points = np.array(points)
    mean_point = np.mean(points, axis=0)
    centered_points = points - mean_point

    # Perform PCA to find the principal direction (slope)
    pca = PCA(n_components=1)
    pca.fit(centered_points)
    
    # Direction vector (slope in 3D)
    direction_vector = pca.components_[0]
    
    # Calculate angles with each axis (in degrees)
    magnitude = np.linalg.norm(direction_vector)
    angles_rad = np.arccos(np.abs(direction_vector) / magnitude)
    angles_deg = np.degrees(angles_rad)
    
    # Create parametric equations (using mean point as reference)
    parametric_eq = {
        'x': f"x = {mean_point[0]:.2f} + {direction_vector[0]:.2f}t",
        'y': f"y = {mean_point[1]:.2f} + {direction_vector[1]:.2f}t",
        'z': f"z = {mean_point[2]:.2f} + {direction_vector[2]:.2f}t"
    }
    
    return {
        'direction_vector': direction_vector,
        'angles_deg': {'x': angles_deg[0], 'y': angles_deg[1], 'z': angles_deg[2]},
        'parametric_equations': parametric_eq
    }

# Example usage
if __name__ == "__main__":
    # Sample points (should be approximately colinear)
    points = [
        [7040, 1145, 0],
        [6965, 1310, 120],
        [6965, 1310, 220],
        [6985, 1415, 300],
        [6975, 1560, 400],
        [6990, 1570, 520],
        [7070, 1660, 600],
        [7110, 1875, 680],
        [7155, 1995, 820],
        [7150, 2295, 920],
        [7195, 2480, 1000],
        [7255, 2700, 1000],
        [7415, 3050, 960],
        [7425, 3115, 940],
        [7415, 3170, 900],
        [7440, 3250, 860],
        [7310, 3635, 680],
        [7225, 3945, 600],
        [7140, 3970, 460],
        [7060, 3995, 400],
        [7170, 3925, 300],
        [7285, 3945, 200]
    ]
    
    results = calculate_3d_line_slope(points)
    
    print("Direction vector (slope in 3D):")
    print(np.round(results['direction_vector'], 4))
    
    print("\nAngles with axes (degrees):")
    print(f"X-axis: {results['angles_deg']['x']:.2f}°")
    print(f"Y-axis: {results['angles_deg']['y']:.2f}°")
    print(f"Z-axis: {results['angles_deg']['z']:.2f}°")
    
    print("\nParametric equations:")
    for eq in results['parametric_equations'].values():
        print(eq)