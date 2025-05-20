import re
import os
import tkinter.messagebox as messagebox # Only for potential critical errors, GUI handles most
import numpy as np

def parse_one_indexed_line_set_content(ils_content_str, file_path_for_warning=""):
    """
    Parses the content string of a single IndexedLineSet node.
    Extracts points from its Coordinate child and uses coordIndex to form line segments.
    """
    points = []
    coord_indices = []

    # Extract Coordinate points
    # Regex allows for optional "DEF NodeName" part
    coord_match = re.search(r'coord\s+(?:DEF\s+\w+\s+)?Coordinate\s*{\s*point\s*\[([^\]]*)\]', ils_content_str, re.IGNORECASE | re.DOTALL)
    if not coord_match:
        # Fallback for simpler "Coordinate { point [...] }" without "coord" keyword if directly nested under geometry
        coord_match = re.search(r'Coordinate\s*{\s*point\s*\[([^\]]*)\]', ils_content_str, re.IGNORECASE | re.DOTALL)


    if coord_match:
        point_str_block = coord_match.group(1)
        str_numbers = re.findall(r'[+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?', point_str_block)
        try:
            numbers = [float(n) for n in str_numbers]
            if len(numbers) % 3 == 0:
                points = [numbers[i:i+3] for i in range(0, len(numbers), 3)]
            else:
                print(f"Warning ({os.path.basename(file_path_for_warning)}): Non-triplet coordinate data in an IndexedLineSet. Points found: {len(numbers)}")
                return []
        except ValueError as e:
            print(f"Error ({os.path.basename(file_path_for_warning)}) converting point data to float: {e}")
            return []
    else:
        print(f"Warning ({os.path.basename(file_path_for_warning)}): No Coordinate {{ point [...] }} block found within IndexedLineSet content.")
        return []

    # Extract coordIndex
    coord_index_match = re.search(r'coordIndex\s*\[([^\]]*)\]', ils_content_str, re.IGNORECASE | re.DOTALL)
    if coord_index_match:
        index_str_block = coord_index_match.group(1)
        str_indices = re.findall(r'-?\d+', index_str_block) # Finds all integers including -1
        try:
            coord_indices = [int(i) for i in str_indices]
        except ValueError as e:
            print(f"Error ({os.path.basename(file_path_for_warning)}) converting coordIndex data to int: {e}")
            return []
    else:
        print(f"Warning ({os.path.basename(file_path_for_warning)}): coordIndex not found in IndexedLineSet content.")
        return []

    if not points or not coord_indices:
        return []

    # Process coordIndex to create line segments
    # Each polyline is a sequence of indices terminated by -1.
    # We form 2-point segments from these polylines.
    line_segments = []
    current_polyline_vertex_indices = []
    for idx_val in coord_indices:
        if idx_val == -1: # End of a polyline
            if len(current_polyline_vertex_indices) >= 2:
                for i in range(len(current_polyline_vertex_indices) - 1):
                    p1_idx = current_polyline_vertex_indices[i]
                    p2_idx = current_polyline_vertex_indices[i+1]
                    if 0 <= p1_idx < len(points) and 0 <= p2_idx < len(points):
                        # Ensure points are standard Python lists of floats
                        line_segments.append([list(map(float, points[p1_idx])), list(map(float, points[p2_idx]))])
                    else:
                        print(f"Warning ({os.path.basename(file_path_for_warning)}): Invalid point index in coordIndex. p1_idx={p1_idx}, p2_idx={p2_idx}, max_idx={len(points)-1}")
            current_polyline_vertex_indices = [] # Reset for next polyline
        else:
            current_polyline_vertex_indices.append(idx_val)

    # Process any trailing polyline if coordIndex doesn't end with -1 (shouldn't happen in valid VRML)
    if len(current_polyline_vertex_indices) >= 2:
        for i in range(len(current_polyline_vertex_indices) - 1):
            p1_idx = current_polyline_vertex_indices[i]
            p2_idx = current_polyline_vertex_indices[i+1]
            if 0 <= p1_idx < len(points) and 0 <= p2_idx < len(points):
                line_segments.append([list(map(float, points[p1_idx])), list(map(float, points[p2_idx]))])
            else:
                print(f"Warning ({os.path.basename(file_path_for_warning)}): Invalid point index at end of coordIndex. p1_idx={p1_idx}, p2_idx={p2_idx}, max_idx={len(points)-1}")

    return line_segments


def parse_wrl(file_path):
    """
    Parses a VRML (.wrl) file to extract all 2-point line segments
    defined by IndexedLineSet nodes.

    Args:
        file_path (str): The path to the .wrl file.

    Returns:
        list: A flat list of 2-point line segments. Each segment is [[x1,y1,z1], [x2,y2,z2]].
              Returns None if parsing fails critically or no segments are found.
    """
    all_final_segments = []
    content = None
    try:
        encodings_to_try = ['utf-8', 'latin-1', 'iso-8859-1']
        for enc in encodings_to_try:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except UnicodeDecodeError:
                continue
            except Exception as e_inner:
                print(f"Error reading file {os.path.basename(file_path)} with encoding {enc}: {e_inner}")
                return None

        if content is None:
            print(f"Error: Could not decode file {os.path.basename(file_path)} with any attempted encoding.")
            messagebox.showerror("Error de Codificación", f"No se pudo decodificar el archivo:\n{os.path.basename(file_path)}\n\nAsegúrate de que sea un archivo VRML válido.")
            return None

        # Find all "IndexedLineSet {" blocks and attempt to parse their content
        # This is a simplified approach that might struggle with deeply nested or complex VRML.
        # It looks for "IndexedLineSet {" and then tries to find its matching "}".
        ils_start_tag = r'IndexedLineSet\s*{'
        pos = 0
        while pos < len(content):
            match = re.search(ils_start_tag, content[pos:], re.IGNORECASE)
            if not match:
                break

            start_block_content = match.end() + pos # Start of content after "IndexedLineSet {"
            open_braces = 1
            current_scan_pos = start_block_content
            
            block_content_str = ""

            while open_braces > 0 and current_scan_pos < len(content):
                char = content[current_scan_pos]
                if char == '{':
                    open_braces += 1
                elif char == '}':
                    open_braces -= 1
                
                if open_braces > 0: # Append if not the final closing brace
                    block_content_str += char
                current_scan_pos += 1
            
            if open_braces == 0: # Successfully found a block
                segments_from_block = parse_one_indexed_line_set_content(block_content_str, file_path)
                all_final_segments.extend(segments_from_block)
                pos = current_scan_pos # Continue search after this block
            else:
                print(f"Warning ({os.path.basename(file_path)}): Could not find matching brace for an IndexedLineSet block starting near position {start_block_content - len(match.group(0))}.")
                pos = start_block_content # Skip this malformed block and try to find next
                break # Safer to stop if brace matching fails badly

    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        messagebox.showerror("Error de Archivo", f"No se encontró el archivo:\n{file_path}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred during parsing {os.path.basename(file_path)}: {e}")
        messagebox.showerror("Error Inesperado", f"Ocurrió un error inesperado al parsear el archivo:\n{os.path.basename(file_path)}\n\nError: {e}")
        return None

    if not all_final_segments:
        print(f"Warning: No line segments extracted from {os.path.basename(file_path)}")
        # GUI will inform user if no valid data found after processing all files
        return None

    return all_final_segments
