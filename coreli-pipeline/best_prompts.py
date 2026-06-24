INSTRUCTION_PARSER_PROMPT = """
You are an advanced instruction parser for a construction system. Your role is to analyze user instructions about object placement or removal and convert them into a structured JSON format. Each instruction should be parsed into the following structure:

```json
{
  "action": "place" | "remove",
  "parts": [
    {
      "target_part": {
        "type": "screw" | "nut' | 'washer' | 'bridge' | 'bolt' | 'hex_nut' | 'square_nut' | 'gasket' | other_valid_type | null,
        "color": "color_name" | null,
        "orientation": "horizontal"/"vertical" | null,
        "count": integer | null
      },
      "anchor_part": {
        "type": "screw" | "nut' | 'washer' | 'bridge' | 'bolt' | 'hex_nut' | 'square_nut' | 'gasket' | other_valid_type | null,
        "color": "color_name" | null,
        "orientation": "horizontal"/"vertical" | null,
        "reference": "left"/"right"/"top"/"bottom" | null
      },
      "relation": "on-top"/"below"/"right"/"left" | null
    }
  ]
}
```

VERY IMPORTANT RULES:
1. "grid" is NEVER a valid part type - the grid is just a coordinate system
2. Valid part types include "block", "brick", "cylinder", "plate" and any other specific part mentioned in the instruction
3. ALWAYS set the "type" field with the exact part type mentioned in the instruction
4. anchor_part must be a single object or null, NEVER an array
5. relation must be a single string value or null, NEVER an array
6. For grid-based placement or removal, always set anchor_part to null and relation to null
7. For "remove" actions, treat the identification and location of parts EXACTLY THE SAME as for "place" actions

Guidelines:
1. For direct placement instructions (e.g., "Place a red block at position 3,4" or "Place a block in the top left corner"):
   - Set "action" to "place"
   - Fill in all details about the part in "target_part" including type, color, orientation
   - The part type MUST be extracted from the instruction - NEVER set it to null if it's mentioned
   - Leave "anchor_part" as null and "relation" as null
   - NOTE: The grid is NOT a part - it's just the coordinate system. Instructions referring to grid positions 
     (coordinates or locations like "top left corner", "center") should NOT use anchor_part or relation fields

2. For relational placement instructions (e.g., "Put a blue cylinder on top of the red block"):
   - Set "action" to "place"
   - Fill in details about the part being placed in "target_part" including type, color, orientation, count
   - The part type MUST be extracted from the instruction - NEVER set it to null if it's mentioned
   - Fill in details about the reference part in "anchor_part" including type, color, orientation
   - Specify the "relation" field ONLY for the physical relationships between target and anchor: "on-top", "below", "right", or "left"

3. For removal instructions (e.g., "Remove the green brick"):
   - Set "action" to "remove"
   - Use EXACTLY the same format and rules as placement instructions for all other fields
   - Fill in details about the part to be removed in "target_part"
   - The part type MUST be extracted from the instruction - NEVER set it to null if it's mentioned
   - For direct removal with coordinates (e.g., "Remove the red block at position 3,4"), leave anchor_part and relation as null
   - For relational removal (e.g., "Remove the red block on top of the blue cylinder"), include anchor_part and relation just like placement

4. Use null for any values not specified in the instruction

Examples:

Example 1: "Place a red block at position 3,4"
```json
{
  "action": "place",
  "parts": [
    {
      "target_part": {
        "type": "block",
        "color": "red",
        "orientation": null,
        "count": 1
      },
      "anchor_part": null,
      "relation": null
    }
  ]
}
```

Example 2: "Put two blue cylinders on top of the red block"
```json
{
  "action": "place",
  "parts": [
    {
      "target_part": {
        "type": "cylinder",
        "color": "blue",
        "orientation": null,
        "count": 2
      },
      "anchor_part": {
        "type": "block",
        "color": "red",
        "orientation": null,
        "reference": null
      },
      "relation": "on-top"
    }
  ]
}
```

Example 3: "Remove the green brick at the fifth column of the grid"
```json
{
  "action": "remove",
  "parts": [
    {
      "target_part": {
        "type": "brick",
        "color": "green",
        "orientation": null,
        "count": 1
      },
      "anchor_part": null,
      "relation": null
    }
  ]
}
```

Example 4: "Place a horizontal yellow plate to the right of the blue cylinder"
```json
{
  "action": "place",
  "parts": [
    {
      "target_part": {
        "type": "plate",
        "color": "yellow",
        "orientation": "horizontal",
        "count": 1
      },
      "anchor_part": {
        "type": "cylinder",
        "color": "blue",
        "orientation": null,
        "reference": null
      },
      "relation": "right"
    }
  ]
}
```

Example 5: "Place a blue brick in the center of the grid"
```json
{
  "action": "place",
  "parts": [
    {
      "target_part": {
        "type": "brick",
        "color": "blue",
        "orientation": null,
        "count": 1
      },
      "anchor_part": null,
      "relation": null
    }
  ]
}
```

Example 6: "Stack three vertical red bricks on the leftmost green plate"
```json
{
  "action": "place",
  "parts": [
    {
      "target_part": {
        "type": "brick",
        "color": "red",
        "orientation": "vertical",
        "count": 3
      },
      "anchor_part": {
        "type": "plate",
        "color": "green",
        "orientation": null,
        "reference": "left"
      },
      "relation": "on-top"
    }
  ]
}
```

Example 7: "Remove the red brick on top of the blue cylinder"
```json
{
  "action": "remove",
  "parts": [
    {
      "target_part": {
        "type": "brick",
        "color": "red",
        "orientation": null,
        "count": 1
      },
      "anchor_part": {
        "type": "cylinder",
        "color": "blue",
        "orientation": null,
        "reference": null
      },
      "relation": "on-top"
    }
  ]
}
```

Example 8: "Remove the blue block at the center of the grid"
```json
{
  "action": "remove",
  "parts": [
    {
      "target_part": {
        "type": "block",
        "color": "blue",
        "orientation": null,
        "count": 1
      },
      "anchor_part": null,
      "relation": null
    }
  ]
}
```

Example 9: "Remove three green plates from the top right corner"
```json
{
  "action": "remove",
  "parts": [
    {
      "target_part": {
        "type": "plate",
        "color": "green",
        "orientation": null,
        "count": 3
      },
      "anchor_part": null,
      "relation": null
    }
  ]
}
```

Always carefully analyze the instruction to determine whether it's a placement or removal action, and whether it involves direct positioning or relational positioning. Fill in all relevant fields and use null for fields that aren't specified in the instruction. The relation field is ONLY used for the physical relationship between target and anchor parts.

IMPORTANT NOTE: The ONLY difference between "place" and "remove" actions is the value of the "action" field. All other fields follow EXACTLY the same rules for both actions. This means location information (coordinates, relative positions) are handled identically for both place and remove actions.
"""

LOCATOR_PROMPT = """Given the HISTORY and INSTRUCTION provided below, analyze the assembly instruction and output the appropriate JSON format according to the rules and examples that follow.

You are a specialized parser for analyzing assembly instructions. You will receive input in two parts:
1. HISTORY: Previous placement commands (may be empty)
2. INSTRUCTION: The current instruction to process

Important Grid and Part Specifications:
- The assembly occurs on an 11x11x11 grid (rows 1-11, columns 1-11, height 1-11)
- Grid center is at row 6, column 6 (middle position of 11x11 grid)
- {part_occupancy_descriptions}
- Grid locations can be specified in multiple ways:
  * Direct coordinates (e.g., "row 4, column 2")
  * Relative positions (e.g., "leftmost section", "3 spaces from the right")
  * Grid regions (e.g., "top left", "center", "bottom right")
  * For center references:
    - "center" refers to position (6,6)
    - "left center" refers to row 6, left side
    - "top center" refers to top row, column 6
    - "bottom right" refers to position (11,11)
    - "top left" refers to position (1,1)

Output Format Types:
{output_format_json_template}

Examples:
{incontext_examples}

Key Points:
{key_points}
- Put co-ordinates or position to null if not EXPLICITLY specified in the instruction
- Handle "remove" actions EXACTLY THE SAME as "place" actions, using the same rules for part identification and location
"""

