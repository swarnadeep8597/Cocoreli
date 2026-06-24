part_occupancy_descriptions = """
- Only horizontal and vertical bridges occupy two consecutive grid cells
- For horizontal/vertical bridges:
  * Each bridge placement in history shows both cells it occupies (e.g., "place bridge at row1,col1,height1; also at row2,col2,height2")
  * When user refers to left/top cell, use coordinates (row1,col1,height1) as anchor
  * When user refers to right/bottom cell, use coordinates (row2,col2,height2) as anchor
  * People may refer to either the left/right cell (for horizontal) or top/bottom cell (for vertical)
"""

output_format_json_template = """
1. For direct placements with specific coordinates:
{
    "direct_placement": true,
    "action_type": str,      # "add" or "remove"
    "parts": {
        "type": "bridge",
        "orientation": str | null,  # "horizontal", "vertical", or null if unspecified
        "color": str | null,        # Color of the bridge or null if not specified
        "row": list | int | null,     # SPAN: List of x coordinates if specified (rows)
                                    # For vertical bridges: x=[row1, row2]
                                    # For horizontal bridges: x is a single row
                                    # DIRECT: Single integer for row
                                    # Use null if not explicitly specified
        "column": list | int | null,     # SPAN: List of y coordinates if specified (columns)
                                    # For horizontal bridges: y=[col1, col2]
                                    # For vertical bridges: y is a single column
                                    # DIRECT: Single integer for column
                                    # Use null if not explicitly specified
        "height": int            # Height/level (defaults to 1 if not specified)
    }[]
}

2. For relative placements:
{
    "direct_placement": false,
    "action_type": str,      # "add" or "remove"
    "relations": [
        {
            "relation": str,          # "on-top", "below", "right", "left"
            "anchor_part": {
                "type": str,          # Type of the reference part (e.g., "bridge")
                "orientation": str | null,  # For bridges: "horizontal", "vertical", or null
                "color": str | null,   # Color of the reference part, null if not specified
                "position": {     # Position of the reference part
                    "row": int | null,  # Row coordinate of reference part, null if not specified
                    "column": int | null,  # Column coordinate of reference part, null if not specified
                    "height": int | null   # Height coordinate of reference part, null if not specified
                },
                "part": str | null # For bridges: "left", "right", "top", "bottom" part
            },
            "target_part": {
                "type": str,      # Type of the target part to place (e.g., "gear")
                "orientation": str | null,  # For bridges: "horizontal", "vertical", or null
                "color": str | null, # Color of the target part, null if not specified
                "count": int | null  # Number of parts to place (default: 1)
            }
        }
    ]
}
"""

incontext_examples = """
1. Horizontal Bridge Span:
INSTRUCTION: Place a horizontal blue bridge in row 7 from column 4 to column 5
Output:
{
    "direct_placement": true,
    "action_type": "add",
    "parts": {
        "type": "bridge",
        "orientation": "horizontal",
        "color": "blue",
        "row": 7,
        "column": [4, 5],
        "height": 1
    }
}

2. Vertical Bridge Span:
INSTRUCTION: Remove a vertical red bridge in column 3 from row 2 to row 3
Output:
{
    "direct_placement": true,
    "action_type": "remove",
    "parts": {
        "type": "bridge",
        "orientation": "vertical",
        "color": "red",
        "row": [2, 3],
        "column": 3,
        "height": 1
    }
}

3. Direct Bridge Placement:
INSTRUCTION: Place a green bridge at the top left corner
Output:
{
    "direct_placement": true,
    "action_type": "add",
    "parts": {
        "type": "bridge",
        "orientation": null,
        "color": "green",
        "row": 1,
        "column": 1,
        "height": 1
    }
}

4. Relative Placement:
HISTORY: Place horizontal bridge yellow at row 4, column 4 and height 1. The horizontal bridge also occupies position row 4, column 5 and height 1.
INSTRUCTION: Remove a red gear on top of the left part of the yellow bridge
Output:
{
    "direct_placement": false,
    "action_type": "remove",
    "relations": [
        {
            "relation": "on-top",
            "anchor_part": {
                "type": "bridge",
                "orientation": "horizontal",
                "color": "yellow",
            "position": {
                "row": 4,
                "column": 4,
                "height": 1
            },
            "part": "left"
        },
        "target_part": {
            "type": "gear",
            "orientation": null,
            "color": "red",
            "count": 1
        }
    ]
}

"""

key_points = """
1. For direct bridge placement, observe whether the instruction:
   - Uses span notation (for horizontal/vertical bridges that occupy multiple cells)
   - Uses direct placement notation (for placing at a specific point)

2. IMPORTANT: Only infer a span (list in either x or y) if there are EXPLICIT cues in the instruction that indicate a bridge joining multiple coordinates:
   - Example span cues: "from column X to Y", "from row A to B", "connecting cells P and Q"
   - If the instruction mentions a location like "top left corner", "center", or any single position, use single integers for both x and y
   - For locations like "top left corner" (1,1,1), "center" (6,6,1), etc., always use single x,y,z coordinates

3. For spans (horizontal/vertical bridges) - ONLY when explicitly indicated:
   - Set "type" to "bridge" and "orientation" to "horizontal" or "vertical"
   - For horizontal: y=[column1, column2], x=single row
   - For vertical: x=[row1, row2], y=single column
   - If coordinates aren't explicitly mentioned, set them to null

4. For direct placement:
   - Set "type" to "bridge" and "orientation" to null if unspecified
   - Both x and y are single integers (not lists)
   - If coordinates aren't explicitly mentioned, set them to null

5. IMPORTANT: Never hallucinate values - if information isn't provided in the instruction:
   - Set color to null if not specified
   - Set x, y, or z coordinates to null if not explicitly mentioned
   - Don't assume coordinate values that aren't given

6. For relative placements:
   - Identify the reference part's type, orientation, color and position
   - For bridges with span, include which part is referenced (left/right/top/bottom)
   - Set the target part's type, color and count
   - Set any unspecified fields to null

7. Grid coordinate system:
   - Convert relative positions to actual coordinates based on 11x11x11 grid
   - x represents rows (top to bottom)
   - y represents columns (left to right)
   - Center is at position (6,6)
   - Leftmost column is 1, rightmost is 11
   - Top row is 1, bottom row is 11
   - Heights range from 1 to 11
   - Support directional terms (left, right, top, bottom)
   - Support distance-based references
   - Support region-based references (corners, center)
"""
