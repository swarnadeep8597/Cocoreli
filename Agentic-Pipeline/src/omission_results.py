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
                        "instruction": instruction,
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

    cleanup_intermediate_files()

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
    
    predicted_actions = []
    for key in tqdm(spec,desc=description):
        input_string = spec[key]['instruction']
        instrction_parts = input_string.split(".")
        actual_first_instruction = instrction_parts[0].strip()
        actual_second_instruction = instrction_parts[1].strip()
        first_instruction = instrction_parts[0].strip() + " " + "The part should be placed at ground level."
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
                "first_string": actual_first_instruction,
                "first_place_actions": first_place_actions,
                "second_string": actual_second_instruction,
                "second_place_actions": second_place_actions
            }
        )

    with open(f"/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli-Clean/ENVIRONMENT/CQ/data/two_parts/output_agentic/{description}_data_llama_agentic.json", "w") as f:
        json.dump(predicted_actions, f,indent=4)

def format_actions_as_strings(output):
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
    simple_part_single = "/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli/code/function_calling/data_template/full_data/one_simple_part_small.json"
    bridge_part_single = "/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli/code/function_calling/data_template/full_data/small_bridge_expanded.json"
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
        specified_input_path="/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli-Clean/ENVIRONMENT/CQ/data/fully_specified.json",
        description="Two_Parts_Fully_Specified"
    )