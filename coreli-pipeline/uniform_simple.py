part_occupancy_descriptions = """
- Most parts occupy a single grid cell
"""

output_format_json_template = """
1. For direct placements with specific coordinates:
{
    "direct_placement": true,
    "action_type": str,      # "add" or "remove"
    "parts": [
        {
            "type": str | null,      # Part type (required)
            "color": str | null,     # Color (null if not specified)
            "position": {
                "row": int | null,
                "column": int | null,
                "height": int    # defaults to 1 if not specified
            }
        }
    ]
}
2. For relative placements:
{
    "direct_placement": false,
    "action_type": str,      # "add" or "remove"
    "relations": [
        {
            "relation": str | null,  # "on-top", "below", "right", "left"
            "anchor_part": {
                "type": str | null,
                "color": str | null,
                "position": {"row": int | null, "column": int | null, "height": int },
                "instance": int | null,  # Which instance of this part (1-based)
                "reference": str | null  # Optional: "left", "right", "top", "bottom" for horizontal/vertical bridges only
            },
            "target_part": {
                "type": str | null,
                "color": str | null,
                "count": int | null
            }
        }
    ]
}
"""

incontext_examples = """

1. Relative Placement With History:
HISTORY: Place a red screw at row 3 column 5 height 1.
INSTRUCTION: Place a blue gear to the left of the red screw
Output:
{
    "direct_placement": false,
    "action_type": "add",
    "relations": [
        {
            "relation": "left",
            "anchor_part": {
                "type": "screw",
                "color": "red",
                "position": {"row": 3, "column": 5, "height": 1},
                "instance": 1,
                "reference": null
            },
            "target_part": {
                "type": "gear",
                "color": "blue",
                "count": 1
            }
        }
    ]
}

HISTORY: Place vertical bridge yellow at row 4, column 4 and height 1. The vertical bridge also occupies postion row 5, column 4 and height 1.
INSTRUCTION: Place a red gear on top of the bottom part of the yellow bridge
Output:
{
    "direct_placement": false,
    "action_type": "add",
    "relations": [
        {
            "relation": "on-top",
            "anchor_part": {
                "type": "bridge",
                "color": "yellow",
                "orientation": "vertical",
                "position": {"row": 5, "column": 4, "height": 1},
                "instance": 1,
                "reference": "bottom"
            },
            "target_part": {
                "type": "gear",
                "color": "red",
                "count": 1
            }
        }
    ]
}

HISTORY: Place a green nut at row 2 column 7 height 1.
INSTRUCTION: Place a yellow screw to the right of the green nut
Output:
{
    "direct_placement": false,
    "action_type": "add",
    "relations": [
        {
            "relation": "right",
            "anchor_part": {
                "type": "nut",
                "color": "green",
                "position": {"row": 2, "column": 7, "height": 1},
                "instance": 1,
                "reference": null
            },
            "target_part": {
                "type": "screw",
                "color": "yellow",
                "count": 1
            }
        }
    ]
}

HISTORY: Place a blue gear at row 4 column 6 height 2.
INSTRUCTION: Remove the blue gear
Output:
{
    "direct_placement": false,
    "action_type": "remove",
    "relations": [
        {
            "relation": null,
            "anchor_part": {
                "type": "gear",
                "color": "blue",
                "position": {"row": 4, "column": 6, "height": 2},
                "instance": 1,
                "reference": null
            },
            "target_part": null
        }
    ]
}

HISTORY: Place horizontal bridge yellow at row 4, column 4 and height 1. The horizontal bridge also occupies postion row 4, column 5 and height 1.
INSTRUCTION: Place a blue screw below the right part of the yellow bridge
Output:
{
    "direct_placement": false,
    "action_type": "add",
    "relations": [
        {
            "relation": "below",
            "anchor_part": {
                "type": "bridge",
                "color": "yellow",
                "orientation": "horizontal",
                "position": {"row": 4, "column": 5, "height": 1},
                "instance": 1,
                "reference": "right"
            },
            "target_part": {
                "type": "screw",
                "color": "blue",
                "count": 1
            }
        }
    ]
}

2. Direct Placement:
INSTRUCTION: Place a red screw in the top left corner
Output:
{
    "direct_placement": true,
    "action_type": "add",
    "parts": [
        {
            "type": "screw",
            "color": "red",
            "position": {
                "row": 1,
                "column": 1,
                "height": 1
            }
        }
    ]
}

"""

key_points = """
1. First determine if the instruction refers to a part in HISTORY:
   - If HISTORY is present, carefully extract part info (type, color, position)
   - Always match anchor parts from HISTORY
   - Always extract target parts from INSTRUCTION
2. For relative placements:
   - Pay close attention to the HISTORY section to identify anchor parts
   - Extract coordinates of the anchor from history accurately 
   - Handle directional relations (left, right, top, bottom, on-top, below)
   - For complex parts like bridges, extract the correct reference point
3. Keep output as simple as possible but complete
4. ALWAYS include colors when mentioned
5. Default height to 1 if not specified
6. For direct placements (no anchor part), handle grid references:
   - Center is at position (6,6) in an 11x11 grid
   - Leftmost column is 1, rightmost is 11
   - Top row is 1, bottom row is 11
7. For removals, extract the part info from HISTORY when needed
"""