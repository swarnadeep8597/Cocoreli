import json
import structlog
import sys
import os
import importlib.util
from typing import List

# Import config directly from the absolute path
config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config.py")
spec = importlib.util.spec_from_file_location("config", config_path)
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

LOG = structlog.get_logger()

# Define PATH dictionary directly in this file
PATH = {
    "input": "data/inputs/{0}.json",    
    "res_raw": "data/outputs/{0}_{1}_{2}_{3}.txt",
    "res_json": "data/outputs/{0}_{1}_{2}_{3}.json",
    "res_call": "data/outputs/{0}_{1}_{2}_{3}_call.txt",
    "prompt": "data/outputs/{0}_{1}_{2}_{3}_prompt.json",
    "functions": "src/functions/{0}.py",
    "actions": "data/outputs/{0}_{1}_{2}.json",
}

def load_conversation(filename: str) -> List[str]:
    # Check if the filename is a full path
    if os.path.isfile(filename):
        file_path = filename
    else:
        file_path = PATH["input"].format(filename)
    
    print(f"Attempting to open file: {file_path}")
    with open(file_path, "r") as file:
        data = json.load(file)
    instructions = [
        item["instruction"].replace("<Architect> ", "")
        for item in data
        if item["instruction"].startswith("<Architect>")
    ]
    return instructions


functions = [
    {
        "name": "place",
        "description": "Place a part on the grid.",
        "parameters": {
            "type": "object",
            "properties": {
                "part": {
                    "type": "string",
                    "description": "The part to place on the grid.",
                    "enum": [
                        "screw",
                        "nut",
                        "washer",
                        "horizontal bridge",
                        "vertical bridge",
                        "bolt",
                        "gasket",
                        "hex nut",
                        "square nut",
                    ],
                },
                "color": {
                    "type": "string",
                    "description": "The color of the part.",
                    "enum": [
                        "blue",
                        "orange",
                        "red",
                        "green",
                        "yellow",
                        "purple",
                        "black",
                        "white",
                        "brown",
                        "magneta",
                    ],
                },
                "x": {
                    "type": "number",
                    "description": "The x-coordinate of the part on the grid.",
                },
                "y": {
                    "type": "number",
                    "description": "The y-coordinate of the part on the grid.",
                },
                "z": {
                    "type": "number",
                    "description": "The z-coordinate of the part on the grid.",
                },
            },
            "required": ["part", "color", "x", "y", "z"],
            "additionalProperties": False,
        },
    },
    {
        "name": "remove",
        "description": "Remove a part from the grid.",
        "parameters": {
            "type": "object",
            "properties": {
                "part": {
                    "type": "string",
                    "description": "The part to remove from the grid.",
                    "enum": [
                        "screw",
                        "nut",
                        "washer",
                        "horizontal bridge",
                        "vertical bridge",
                        "bolt",
                        "gasket",
                        "hex nut",
                        "square nut",
                    ],
                },
                "color": {
                    "type": "string",
                    "description": "The color of the part.",
                    "enum": [
                        "blue",
                        "orange",
                        "red",
                        "green",
                        "yellow",
                        "purple",
                        "black",
                        "white",
                        "brown",
                        "magneta",
                    ],
                },
                "x": {
                    "type": "number",
                    "description": "The x-coordinate of the part on the grid.",
                },
                "y": {
                    "type": "number",
                    "description": "The y-coordinate of the part on the grid.",
                },
                "z": {
                    "type": "number",
                    "description": "The z-coordinate of the part on the grid.",
                },
            },
            "required": ["part", "x", "y", "z"],
            "additionalProperties": False,
        },
    },
]
