import re
import os
import tkinter.messagebox as messagebox # Import here for potential internal use, though GUI should handle most user feedback

def parse_wrl(file_path):
    """
    Parses a VRML (.wrl) file to extract 3D point coordinates,
    keeping points from different blocks separate.

    Args:
        file_path (str): The path to the .wrl file.

    Returns:
        list: A list of lists, where each inner list contains [x, y, z]
                coordinates from a single 'Coordinate { point [...] }' block.
                Returns None if parsing fails critically or no points are found.
    """
    all_segments = []
    try:
        # Use 'latin-1' or 'iso-8859-1' if 'utf-8' fails, common for older files
        encodings_to_try = ['utf-8', 'latin-1', 'iso-8859-1']
        content = None
        for enc in encodings_to_try:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                break # Stop if successful
            except UnicodeDecodeError:
                continue # Try next encoding
            except Exception as e_inner: # Catch other potential file reading errors
                print(f"Error reading file {os.path.basename(file_path)} with encoding {enc}: {e_inner}")
                return None # If any other read error occurs, fail parsing

        if content is None:
            print(f"Error: Could not decode file {os.path.basename(file_path)} with any attempted encoding.")
            # Let the caller (GUI) decide to show a message
            return None

        # Find all coordinate blocks
        point_blocks = re.findall(r'Coordinate\s*{\s*point\s*\[([^\]]*)\]', content, re.IGNORECASE | re.DOTALL)
        if not point_blocks:
            print(f"Warning: No 'Coordinate {{ point [...] }}' blocks found in {file_path}")
            return None # No points found is treated as failure for simplicity here

        # Process each block
        for i, block in enumerate(point_blocks):
            str_numbers = re.findall(r'[+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?', block)
            segment_points = []
            try:
                numbers = [float(n) for n in str_numbers]
                # Validate coordinate triplets
                if len(numbers) % 3 != 0:
                    print(f"Warning: Non-triplet data in block {i+1} of {os.path.basename(file_path)}. Using full triplets.")
                    num_triplets = len(numbers) // 3
                    if num_triplets == 0: continue # Skip block if no full triplets
                    numbers = numbers[:num_triplets * 3]

                points_in_block = [numbers[j:j+3] for j in range(0, len(numbers), 3)]
                if points_in_block:
                    segment_points.extend(points_in_block)

            except ValueError as e:
                # Log error, but let GUI inform user if needed
                print(f"Error converting string to float in block {i+1} of {os.path.basename(file_path)}: {e}")
                # Optionally re-raise or return specific error code
                continue # Skip this block

            if segment_points:
                    all_segments.append(segment_points)

        if not all_segments:
                print(f"Warning: No valid points extracted from any block in {file_path}")
                return None # Return None if no segments were successfully parsed

        return all_segments # Success

    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        # Let the caller (GUI) handle the FileNotFoundError message
        return None
    except Exception as e:
        # Catch any other unexpected error during parsing
        print(f"An unexpected error occurred during parsing {os.path.basename(file_path)}: {e}")
        return None # Indicate failure
