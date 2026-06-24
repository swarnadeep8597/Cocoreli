import json
from rich.prompt import Prompt
import config
from core.agents.raw import Builder, Builder_allinone, Coder, Detector, Locator, Validator, PATH
from core.models import Clarification, Message, RoleType, ValidInstruction, InvalidInstruction
from utils.data import load_conversation
from utils import data
import structlog
import os
from typing import List, Tuple
import glob
from tqdm import tqdm
LOG = structlog.get_logger()
import ast
import re
# Define models with fallbacks
MODELS = {
    "primary": "CLAUDE",
    "fallback": "ollama"  # Local fallback model
}
model = "LLAMA"

# Create necessary directories
os.makedirs("data/outputs", exist_ok=True)
os.makedirs("data/inputs", exist_ok=True)

# Add this inside the for-loop after history.append(...)
def cleanup_intermediate_files():
    intermediate_dir = "data/outputs"  # update this to the correct folder
    patterns = ["*.json", "*.txt", "*.log"]  # add/adjust as needed
    for pattern in patterns:
        for file in glob.glob(os.path.join(intermediate_dir, pattern)):
            try:
                os.remove(file)
            except Exception as e:
                print(f"Warning: could not delete {file} — {e}")

def get_agentic_llama_70b_results(filename="dummy",instructions="dummy",silent_mode=False):
    """
    Processes a batch of instructions with or without interactivity.
    
    Returns:
        actions: List of output JSONs per instruction (even if underspecified)
        cq_logs: List of clarifications that were skipped (empty if not in silent_mode)
    """
    history = []
    actions = []
    functions = data.functions
    cq_logs = []

    for instruction in instructions:
        validator = Validator(model=model, input_name=filename, history=history)
        result = validator.run(instruction, functions)

        while True:
            if not isinstance(result, ValidInstruction):
                if silent_mode:
                    cq_logs.append({
                        "Instruction": instruction,
                        "cq": result.error_message if isinstance(result, InvalidInstruction) else result.question
                    })
                    # Proceed without resolving clarification
                    result = ValidInstruction(instruction=instruction, type="default")
                    break
                else:
                    res = result.error_message if isinstance(result, InvalidInstruction) else result.question
                    ans = Prompt.ask(res)
                    result = validator.run(ans, functions)
            else:
                break

        if result.type == "message":
            continue

        instruction = result.instruction
        locator = Locator(model=model, input_name=filename, history=history)
        detector = Detector(model=model, input_name=filename, history=history)

        result = locator.run(instruction, functions)
        instruction = result.instruction
        #result = detector.run(instruction, functions)

        #for structure_plan in result.structures:
        #    coder = Coder(model=model, input_name=filename, history=history)
        #    result = coder.run(structure_plan.plan, functions)

        builder = Builder(model=model, input_name=filename, history=history)
        result = builder.run(instruction, functions)
        history.append(Message(role=RoleType.ASSISTANT, content=result.message))
        actions.append(result.model_dump(by_alias=True, mode="json"))

    #cleanup_intermediate_files()

    return actions, cq_logs

def get_output(underspecified_input_path,description="Color_Omission"):
    with open(underspecified_input_path, "r") as f:
        un_spec = json.load(f)
    
    predicted_actions = []
    for key in tqdm(un_spec,desc=description):
        #print(un_spec[key])
        input_string = un_spec[key]['string_to_process']
        instrction_parts = input_string.split(".")
        first_instruction = instrction_parts[0].strip()
        second_instruction = instrction_parts[1].strip()
        
        #print(f"First instruction: {first_instruction}")
        #print(f"Second instruction: {second_instruction}")
        #return
        first_output = get_agentic_llama_70b_results(
            instructions=[first_instruction], 
            silent_mode=True
        )
        #first_place_actions = format_actions_as_strings(first_output)
        first_place_actions = first_output
        #print(f"First place actions: {first_place_actions}")
        #return
        #for action in first_place_actions:
        #    second_input  = first_instruction + "\n" + action + "\n" 
        second_input = first_instruction + "\n" +str(first_place_actions) + "\n" 
        second_input = second_input + second_instruction
        second_output = get_agentic_llama_70b_results(
            instructions=[second_input], 
            silent_mode=True
        )
        #second_place_actions = format_actions_as_strings(second_output)
        second_place_actions = second_output
        predicted_actions.append(
            {
                "first_string": first_instruction,
                "first_place_actions": first_place_actions,
                "second_string": second_instruction,
                "second_place_actions": second_place_actions
            }
        )

    with open(f"/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli-Agentic/coreli/src/data/actual_ouputs/{description}_data_llama_agentic.json", "w") as f:
        json.dump(predicted_actions, f,indent=4)

def get_output_two_fully_specified_instructions(specified_input_path,description="Two_Parts_Fully_Specified"):
    with open(specified_input_path, "r") as f:
        spec = json.load(f)
    
    # Create output directory if it doesn't exist
    output_dir = f"/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Honest-Coreli/clean_code/data/Task-4/o_data/output_agentic_2"
    os.makedirs(output_dir, exist_ok=True)
    
    # File to store all actions (we'll update this incrementally)
    output_file = f"{output_dir}/{description}_data_llama_agentic.json"
    
    # Initialize with empty array if file doesn't exist, otherwise load existing data
    if os.path.exists(output_file):
        with open(output_file, "r") as f:
            try:
                predicted_actions = json.load(f)
                # If it's not a list (e.g., it's a dict with results field), extract the list
                if isinstance(predicted_actions, dict) and "results" in predicted_actions:
                    predicted_actions = predicted_actions["results"]
            except json.JSONDecodeError:
                # File exists but is empty or invalid
                predicted_actions = []
    else:
        predicted_actions = []
    
    # Track which keys we've already processed
    processed_keys = {action.get("id", i) for i, action in enumerate(predicted_actions) 
                    if isinstance(action, dict)}
    
    # Add overall progress bar
    overall_progress = tqdm(total=len(spec), desc=f"Overall {description} Progress", position=0)
    # Update progress bar to reflect already processed items
    overall_progress.update(len(processed_keys))
    
    # Process each item
    for key in tqdm(spec, desc=f"Processing {description} Items", position=1, leave=False):
        # Skip if we've already processed this key
        if key in processed_keys:
            LOG.info(f"Skipping already processed key: {key}")
            continue
            
        input_string = spec[key]['Instruction']
        instrction_parts = input_string.split(".")
        actual_first_instruction = instrction_parts[0].strip()
        actual_second_instruction = instrction_parts[1].strip()
        first_instruction = instrction_parts[0].strip() + " " + "The part should be placed at ground level."
        second_instruction = instrction_parts[1].strip()
        
        #print(f"First instruction: {first_instruction}")
        #print(f"Second instruction: {second_instruction}")
        #return
        
        # Error handling for first instruction
        try:
            first_output = get_agentic_llama_70b_results(
                instructions=[first_instruction], 
                silent_mode=True
            )
            first_cq = first_output[1] if len(first_output) > 1 else []
            
            # Process the first output
            try:
                first_place_actions = format_place_actions(first_output)
            except Exception as e:
                LOG.error(f"Error formatting first place actions for key {key}: {str(e)}")
                first_place_actions = []
        except Exception as e:
            LOG.error(f"Error processing first instruction for key {key}: {str(e)}")
            first_output = ([], [])
            first_place_actions = []
            first_cq = []
        
        # Prepare second input - handle case where first_place_actions might be empty
        if first_place_actions and len(first_place_actions) > 0:
            second_input = str(first_place_actions[0]) + "\n"
        else:
            second_input = "No actions from first instruction.\n"
        
        second_input = second_input + second_instruction
        
        # Error handling for second instruction
        try:
            second_output = get_agentic_llama_70b_results(
                instructions=[second_input], 
                silent_mode=True
            )
            second_cq = second_output[1] if len(second_output) > 1 else []
            
            # Process the second output
            try:
                second_place_actions = format_place_actions(second_output)
            except Exception as e:
                LOG.error(f"Error formatting second place actions for key {key}: {str(e)}")
                second_place_actions = []
        except Exception as e:
            LOG.error(f"Error processing second instruction for key {key}: {str(e)}")
            second_output = ([], [])
            second_place_actions = []
            second_cq = []
        # Create the action with an ID field to track processed items
        action = {
            "id": key,  # Use the key as an ID
            "first_string": actual_first_instruction,
            "first_place_actions": first_place_actions,
            "first_cq": first_cq,
            "second_string": actual_second_instruction,
            "second_cq": second_cq,
            "second_place_actions": second_place_actions
        }
        
        # Append to our list
        predicted_actions.append(action)
        
        # Save after each item is processed
        with open(output_file, "w") as f:
            json.dump(predicted_actions, f, indent=4)
            
        # Mark as processed
        processed_keys.add(key)
        
        # Update the overall progress bar
        overall_progress.update(1)
    
    # Close the progress bar
    overall_progress.close()
    
    # Final save (redundant but ensures everything is saved)
    with open(output_file, "w") as f:
        json.dump(predicted_actions, f, indent=4)
        
    LOG.info(f"Completed processing {len(predicted_actions)} items for {description}")
    return predicted_actions

def format_place_actions(actions_tuple):
    """
    Extract place actions from a tuple containing lists of JSON objects
    and convert them to strings in the format: "place part color x y z"
    
    Args:
        actions_tuple: A tuple containing lists of action dictionaries
        
    Returns:
        List of formatted action strings
    """
    result = []
    
    # Check if input is a tuple
    if not isinstance(actions_tuple, tuple):
        print(f"Expected tuple, got {type(actions_tuple)}")
        return result
    
    # Process the first element of the tuple (list of actions)
    if len(actions_tuple) > 0:
        actions_list = actions_tuple[0]
        
        for action_item in actions_list:
            if isinstance(action_item, dict) and 'actions' in action_item:
                for action in action_item['actions']:
                    if action.get('tool_name') == 'place' and 'parameters' in action:
                        # Extract parameter values
                        part = color = x = y = z = 'null'
                        for param in action['parameters']:
                            if param['name'] == 'part':
                                part = param['value']
                            elif param['name'] == 'color':
                                color = param['value']
                            elif param['name'] == 'x':
                                x = param['value']
                            elif param['name'] == 'y':
                                y = param['value']
                            elif param['name'] == 'z':
                                z = param['value']
                        
                        # Format the string and add to results
                        result.append(f"place {part} {color} {x} {y} {z}")
    
    return result

def parse_action_string(action_string):
    """
    Parse a string representation of actions and extract place actions
    in the format: "place part color x y z"
    
    Args:
        action_string: String representation of actions like the one in the comment
        
    Returns:
        List of formatted action strings
    """
    result = []
    
    # Use regex to find all tool_name and parameters sections
    tool_pattern = re.compile(r"'tool_name':\s*'place'")
    if tool_pattern.search(action_string):
        # Extract part value
        part_match = re.search(r"'name':\s*'part'.*?'value':\s*'([^']*)'", action_string)
        part = part_match.group(1) if part_match else 'null'
        
        # Extract color value
        color_match = re.search(r"'name':\s*'color'.*?'value':\s*'([^']*)'", action_string)
        color = color_match.group(1) if color_match else 'null'
        
        # Extract x value
        x_match = re.search(r"'name':\s*'x'.*?'value':\s*(\d+)", action_string)
        x = x_match.group(1) if x_match else 'null'
        
        # Extract y value
        y_match = re.search(r"'name':\s*'y'.*?'value':\s*(\d+)", action_string)
        y = y_match.group(1) if y_match else 'null'
        
        # Extract z value
        z_match = re.search(r"'name':\s*'z'.*?'value':\s*(\d+)", action_string)
        z = z_match.group(1) if z_match else 'null'
        
        # Format the string and add to results
        result.append(f"place {part} {color} {x} {y} {z}")
    
    return result


def extract_place_actions(actions_list):
    """
    Extract place actions from a list structure like first_place_actions or second_place_actions
    and convert them to strings in the format: "place part color x y z"
    
    Args:
        actions_list: A list structure from the JSON file (e.g., item['first_place_actions'])
        
    Returns:
        List of formatted action strings
    """
    result = []
    actions_list = actions_list[0]
    print(f"Actions list: {actions_list}")
    return
    # Handle empty or non-list input
    if not actions_list or not isinstance(actions_list, list):
        print(f"Actions list is empty or not a list: {actions_list}")
        return result
    
    # Navigate through the nested structure
    for group in actions_list:
        if isinstance(group, list):
            for item in group:
                if isinstance(item, dict) and 'actions' in item:
                    for action in item['actions']:
                        if action.get('tool_name') == 'place' and 'parameters' in action:
                            # Extract parameter values
                            part = color = x = y = z = 'null'
                            for param in action['parameters']:
                                if param['name'] == 'part':
                                    part = param['value']
                                elif param['name'] == 'color':
                                    color = param['value']
                                elif param['name'] == 'x':
                                    x = param['value']
                                elif param['name'] == 'y':
                                    y = param['value']
                                elif param['name'] == 'z':
                                    z = param['value']
                            
                            # Format the string and add to results
                            result.append(f"place {part} {color} {x} {y} {z}")
    
    return result


def format_actions_as_strings_temp(output):
    """
    Formats the action JSON object into a string representation.
    
    Args:
        output: Tuple containing (actions, cq_logs) where actions is a list of action dictionaries
        
    Returns:
        List of formatted strings like: "place (part_value, color_value, x_value, y_value, z_value)"
    """
    formatted_actions = []
    actions = output[0]  # Get the actions from the tuple
    
    # Handle the case where actions is a dictionary with an 'actions' key
    if isinstance(actions, dict) and 'actions' in actions:
        actions = actions['actions']
    
    for action_obj in actions:
        if action_obj.get('tool_name') == 'place':
            # Initialize default values
            part = 'null'
            color = 'null'
            x = 'null'
            y = 'null'
            z = 'null'
            
            # Extract values if present
            for param in action_obj.get('parameters', []):
                if param['name'] == 'part':
                    part = param['value']
                elif param['name'] == 'color':
                    color = param['value']
                elif param['name'] == 'x':
                    x = param['value']
                elif param['name'] == 'y':
                    y = param['value']
                elif param['name'] == 'z':
                    z = param['value']
            
            # Format the string
            formatted_action = f"place ({part}, {color}, {x}, {y}, {z})"
            formatted_actions.append(formatted_action)
    
    return formatted_actions


def get_output_single_step(input_path,description="Simple_Part_Single"):
    with open(input_path, "r") as f:
        un_spec = json.load(f)
    
    predicted_actions = []
    for key in tqdm(un_spec,desc=description):
        actual_input = un_spec[key]['Instruction']
        first_instruction = un_spec[key]['Instruction'] + " " + "The part should be placed at ground level."
        true_output = un_spec[key]['gold']
        
        if true_output['part'] == "null" or true_output['color'] == "null" or true_output['x'] == "null" or true_output['y'] == "null" or true_output['z'] == "null" or true_output['orientation'] == "null":
            continue
        else:
            print(f"First instruction: {first_instruction}")
        #return
        first_output = get_agentic_llama_70b_results(
            instructions=[first_instruction], 
            silent_mode=True
        )
        #first_output = un_spec[key]['gold']
        #print(f"First output: {first_output}")
        #print('--------------------------------')
        #print(f"First instruction: {first_instruction}")
        #return
        predicted_actions.append(
            {
                "first_string": actual_input,
                "first_place_actions": first_output,
                "true_output": true_output
            }
        )
    #return
    with open("/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli-Clean/ENVIRONMENT/CQ/data/single_parts/outputs_agentic/bridge_part_fully_specified_data_llama_agentic.json", "w") as f:
        json.dump(predicted_actions, f,indent=4)
    
    


if __name__ == "__main__":
    #get_output(
    #    underspecified_input_path="/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli-Clean/ENVIRONMENT/CQ/data/part_omission_data.json",
    #    description="Parts_Omission"
    #)
    #simple_part_single = "/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli/code/function_calling/data_template/full_data/one_simple_part_small.json"
    #bridge_part_single = "/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli/code/function_calling/data_template/full_data/small_bridge_expanded.json"
    #get_output_single_step(
    #    underspecified_input_path=simple_part_single,
    #    description="Simple_Part_Single"
    #)
    #get_output_single_step(
    #    underspecified_input_path=bridge_part_single,
    #    description="Bridge_Part_Single"
    #)

    #get_output_single_step(
    #    input_path="/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli-Clean/ENVIRONMENT/CQ/data/small_bridge_expanded.json",
    #    description="Bridge_Part_Single"
    #)

    get_output_two_fully_specified_instructions(
        specified_input_path="/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Honest-Coreli/clean_code/data/Task-4/i_data/multi_turn_2_part_data.json",
        description="Two_Parts_Fully_UnSpecified"
    )