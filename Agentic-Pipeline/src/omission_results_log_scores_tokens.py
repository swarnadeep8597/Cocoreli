import json
import time
from datetime import datetime
from rich.prompt import Prompt
import config
from core.agents.raw import Builder, Builder_allinone, Coder, Detector, Locator, Validator, PATH
from core.models import Clarification, Message, RoleType, ValidInstruction, InvalidInstruction
from utils.data import load_conversation
from utils import data
import structlog
import os
from typing import List, Tuple, Dict, Any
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

def estimate_tokens(text):
    """
    Estimate the number of tokens in a text string.
    This is a rough approximation - tokens are typically 4 characters on average.
    
    Args:
        text: The text to estimate tokens for
        
    Returns:
        Estimated token count
    """
    if not text:
        return 0
    # GPT models use roughly 4 characters per token on average
    return len(str(text)) // 4

def save_intermediate_metrics(metrics, output_dir, description, current_key=None):
    """
    Save intermediate metrics to a separate file for monitoring and recovery
    
    Args:
        metrics: Dictionary containing the metrics
        output_dir: Directory to save the metrics file
        description: Description of the run
        current_key: The current key being processed (if any)
    """
    # Create a copy of metrics to avoid modifying the original
    metrics_copy = metrics.copy()
    
    # Add timestamp and current key
    metrics_copy["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if current_key:
        metrics_copy["current_key"] = current_key
    
    # Calculate derived metrics
    if metrics_copy["processed_items"] > 0:
        metrics_copy["average_time_per_item"] = metrics_copy["total_time"] / metrics_copy["processed_items"]
        metrics_copy["average_tokens_per_item"] = metrics_copy["total_tokens"] / metrics_copy["processed_items"]
    else:
        metrics_copy["average_time_per_item"] = 0
        metrics_copy["average_tokens_per_item"] = 0
    
    # Save to file
    metrics_file = f"{output_dir}/{description}_metrics.json"
    try:
        with open(metrics_file, "w") as f:
            json.dump(metrics_copy, f, indent=4)
    except Exception as e:
        LOG.error(f"Failed to save intermediate metrics: {str(e)}")

def get_output_two_fully_specified_instructions(specified_input_path,description="Two_Parts_Fully_Specified"):
    # Start timing the entire process
    start_total_time = time.time()
    
    # Initialize metrics tracking
    total_metrics = {
        "total_time": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_tokens": 0,
        "processed_items": 0,
        "start_time": start_total_time,
        "items_with_errors": 0,
        "first_instruction_metrics": [],
        "second_instruction_metrics": [],
        "steps_completed": 0,
        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(specified_input_path, "r") as f:
        spec = json.load(f)
    
    # Create output directory if it doesn't exist
    output_dir = f"/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Honest-Coreli/clean_code/data/Task-4/o_data/output_agentic_2"
    os.makedirs(output_dir, exist_ok=True)
    
    # File to store all actions (we'll update this incrementally)
    output_file = f"{output_dir}/{description}_data_llama_agentic.json"
    
    # Metrics file for tracking progress
    metrics_file = f"{output_dir}/{description}_metrics.json"
    
    # Check if we have existing metrics to resume from
    if os.path.exists(metrics_file):
        try:
            with open(metrics_file, "r") as f:
                saved_metrics = json.load(f)
                # Update our metrics with saved values
                for key, value in saved_metrics.items():
                    if key in total_metrics and key != "start_time":
                        total_metrics[key] = value
                LOG.info(f"Resuming from saved metrics. Already processed {total_metrics['processed_items']} items.")
        except Exception as e:
            LOG.warning(f"Failed to load saved metrics: {str(e)}")
    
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
                    if isinstance(action, dict) and action.get("id") != "metrics_summary"}
    
    # Update metrics for already processed items
    total_metrics["processed_items"] = len(processed_keys)
    
    # Save initial metrics
    total_metrics["total_time"] = time.time() - total_metrics["start_time"]
    save_intermediate_metrics(total_metrics, output_dir, description)
    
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
        #first_instruction = instrction_parts[0].strip() + " " + "The part should be placed at ground level."
        first_instruction = instrction_parts[0].strip()
        second_instruction = instrction_parts[1].strip()
        
        #print(f"First instruction: {first_instruction}")
        #print(f"Second instruction: {second_instruction}")
        #return
        
        # Update step tracking
        total_metrics["steps_completed"] += 1
        total_metrics["current_step"] = f"Processing first instruction for key {key}"
        total_metrics["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        
        # Save intermediate metrics before starting first instruction
        total_metrics["total_time"] = time.time() - total_metrics["start_time"]
        save_intermediate_metrics(total_metrics, output_dir, description, key)
        
        # Error handling for first instruction
        try:
            # Always assume we can get metrics - the test approach isn't reliable
            try_get_metrics = True
            
            # Log that we're starting with metrics collection
            LOG.info(f"Starting metrics collection for key {key}")
            
            # Call the function based on whether it supports metrics
            if try_get_metrics:
                first_output, first_cq, first_metrics = get_agentic_llama_70b_results(
                    instructions=[first_instruction], 
                    silent_mode=True
                )
                
                # Log the received metrics
                LOG.info(f"First instruction metrics received: {first_metrics}")
                
                # Check if we got valid metrics or need to estimate
                input_tokens = first_metrics.get("total_input_tokens", 0)
                output_tokens = first_metrics.get("total_output_tokens", 0)
                total_tokens = first_metrics.get("total_tokens", 0)
                
                # If metrics are 0 or None, estimate them
                if not input_tokens:
                    input_tokens = estimate_tokens(first_instruction)
                    LOG.info(f"Estimated input tokens: {input_tokens}")
                
                if not output_tokens and first_output:
                    output_tokens = estimate_tokens(str(first_output))
                    LOG.info(f"Estimated output tokens: {output_tokens}")
                
                if not total_tokens:
                    total_tokens = input_tokens + output_tokens
                
                # Update total metrics
                total_metrics["total_input_tokens"] += input_tokens
                total_metrics["total_output_tokens"] += output_tokens
                total_metrics["total_tokens"] += total_tokens
                
                # Store individual metrics for this item
                first_item_metrics = {
                    "key": key,
                    "instruction": first_instruction,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "estimated": not (first_metrics.get("total_input_tokens") or first_metrics.get("total_output_tokens"))
                }
                total_metrics["first_instruction_metrics"].append(first_item_metrics)
            else:
                first_output = get_agentic_llama_70b_results(
                    instructions=[first_instruction], 
                    silent_mode=True
                )
                print(f"First output: {first_output}")
                print(format_place_actions(first_output))
                return
                first_cq = first_output[1] if len(first_output) > 1 else []
                
                # Estimate tokens since we don't have metrics
                input_tokens = estimate_tokens(first_instruction)
                output_tokens = estimate_tokens(str(first_output))
                total_tokens = input_tokens + output_tokens
                
                LOG.info(f"Estimated tokens for first instruction - input: {input_tokens}, output: {output_tokens}")
                
                # Update total metrics
                total_metrics["total_input_tokens"] += input_tokens
                total_metrics["total_output_tokens"] += output_tokens
                total_metrics["total_tokens"] += total_tokens
                
                # Store individual metrics for this item
                first_item_metrics = {
                    "key": key,
                    "instruction": first_instruction,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "estimated": True
                }
                total_metrics["first_instruction_metrics"].append(first_item_metrics)
            
            # Process the first output
            try:
                print(f"First output: {first_output}")
                first_place_actions = format_place_actions(first_output)
                print(f"First place actions: {first_place_actions}")
                return
            except Exception as e:
                LOG.error(f"Error formatting first place actions for key {key}: {str(e)}")
                first_place_actions = []
                total_metrics["items_with_errors"] += 1
        except Exception as e:
            LOG.error(f"Error processing first instruction for key {key}: {str(e)}")
            first_output = ([], [])
            first_place_actions = []
            first_cq = []
            total_metrics["items_with_errors"] += 1
            
        # Update and save metrics after first instruction
        total_metrics["steps_completed"] += 1
        total_metrics["current_step"] = f"Completed first instruction for key {key}"
        total_metrics["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        total_metrics["total_time"] = time.time() - total_metrics["start_time"]
        save_intermediate_metrics(total_metrics, output_dir, description, key)
        
        # Prepare second input - handle case where first_place_actions might be empty
        if first_place_actions and len(first_place_actions) > 0:
            second_input = str(first_place_actions[0]) + "\n"
        else:
            second_input = "No actions from first instruction.\n"
        
        second_input = second_input + second_instruction
        
        # Update step tracking for second instruction
        total_metrics["steps_completed"] += 1
        total_metrics["current_step"] = f"Processing second instruction for key {key}"
        total_metrics["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        total_metrics["total_time"] = time.time() - total_metrics["start_time"]
        save_intermediate_metrics(total_metrics, output_dir, description, key)
        
        # Error handling for second instruction
        try:
            # Call the function based on whether it supports metrics (reusing try_get_metrics from above)
            if try_get_metrics:
                second_output, second_cq, second_metrics = get_agentic_llama_70b_results(
                    instructions=[second_input], 
                    silent_mode=True
                )
                
                # Log the received metrics
                LOG.info(f"Second instruction metrics received: {second_metrics}")
                
                # Check if we got valid metrics or need to estimate
                input_tokens = second_metrics.get("total_input_tokens", 0)
                output_tokens = second_metrics.get("total_output_tokens", 0)
                total_tokens = second_metrics.get("total_tokens", 0)
                
                # If metrics are 0 or None, estimate them
                if not input_tokens:
                    input_tokens = estimate_tokens(second_input)
                    LOG.info(f"Estimated input tokens: {input_tokens}")
                
                if not output_tokens and second_output:
                    output_tokens = estimate_tokens(str(second_output))
                    LOG.info(f"Estimated output tokens: {output_tokens}")
                
                if not total_tokens:
                    total_tokens = input_tokens + output_tokens
                
                # Update total metrics
                total_metrics["total_input_tokens"] += input_tokens
                total_metrics["total_output_tokens"] += output_tokens
                total_metrics["total_tokens"] += total_tokens
                
                # Store individual metrics for this item
                second_item_metrics = {
                    "key": key,
                    "instruction": second_instruction,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "estimated": not (second_metrics.get("total_input_tokens") or second_metrics.get("total_output_tokens"))
                }
                total_metrics["second_instruction_metrics"].append(second_item_metrics)
            else:
                second_output = get_agentic_llama_70b_results(
                    instructions=[second_input], 
                    silent_mode=True
                )
                second_cq = second_output[1] if len(second_output) > 1 else []
                
                # Estimate tokens since we don't have metrics
                input_tokens = estimate_tokens(second_input)
                output_tokens = estimate_tokens(str(second_output))
                total_tokens = input_tokens + output_tokens
                
                LOG.info(f"Estimated tokens for second instruction - input: {input_tokens}, output: {output_tokens}")
                
                # Update total metrics
                total_metrics["total_input_tokens"] += input_tokens
                total_metrics["total_output_tokens"] += output_tokens
                total_metrics["total_tokens"] += total_tokens
                
                # Store individual metrics for this item
                second_item_metrics = {
                    "key": key,
                    "instruction": second_instruction,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "estimated": True
                }
                total_metrics["second_instruction_metrics"].append(second_item_metrics)
            
            # Process the second output
            try:
                second_place_actions = format_place_actions(second_output)
            except Exception as e:
                LOG.error(f"Error formatting second place actions for key {key}: {str(e)}")
                second_place_actions = []
                total_metrics["items_with_errors"] += 1
        except Exception as e:
            LOG.error(f"Error processing second instruction for key {key}: {str(e)}")
            second_output = ([], [])
            second_place_actions = []
            second_cq = []
            total_metrics["items_with_errors"] += 1
            
        # Update step tracking after second instruction
        total_metrics["steps_completed"] += 1
        total_metrics["current_step"] = f"Completed second instruction for key {key}"
        total_metrics["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        total_metrics["total_time"] = time.time() - total_metrics["start_time"]
        save_intermediate_metrics(total_metrics, output_dir, description, key)
        # Create the action with an ID field to track processed items
        action = {
            "id": key,  # Use the key as an ID
            "first_string": actual_first_instruction,
            "first_place_actions": first_place_actions,
            "first_cq": first_cq,
            "second_string": actual_second_instruction,
            "second_cq": second_cq,
            "second_place_actions": second_place_actions,
            "_item_metrics": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "processing_time": time.time() - total_metrics["start_time"] - total_metrics["total_time"]
            }
        }
        
        # Update processed items count
        total_metrics["processed_items"] += 1
        
        # Append to our list
        predicted_actions.append(action)
        
        # Update metrics for the current run
        total_metrics["total_time"] = time.time() - total_metrics["start_time"]
        total_metrics["current_step"] = f"Completed processing for key {key}"
        total_metrics["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        
        # Create metrics summary for this point in time
        current_metrics_summary = {
            "id": "metrics_summary",
            "total_time_seconds": total_metrics["total_time"],
            "total_input_tokens": total_metrics["total_input_tokens"],
            "total_output_tokens": total_metrics["total_output_tokens"],
            "total_tokens": total_metrics["total_tokens"],
            "processed_items": total_metrics["processed_items"],
            "items_with_errors": total_metrics["items_with_errors"],
            "average_time_per_item": total_metrics["total_time"] / max(total_metrics["processed_items"], 1),
            "average_tokens_per_item": total_metrics["total_tokens"] / max(total_metrics["processed_items"], 1),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "completion_percentage": (total_metrics["processed_items"] / len(spec)) * 100
        }
        
        # For the last item, include the overall metrics in the output
        if total_metrics["processed_items"] == len(spec):
            # Add metrics to the last action for reference
            action["_run_metrics"] = current_metrics_summary
            
            # Update the action in the list
            predicted_actions[-1] = action
            
            # Also add the metrics as a separate entry
            predicted_actions.append(current_metrics_summary)
            
            # Log the final metrics
            LOG.info(f"Run completed", 
                    total_time=current_metrics_summary["total_time_seconds"],
                    total_tokens=current_metrics_summary["total_tokens"],
                    processed_items=current_metrics_summary["processed_items"],
                    items_with_errors=current_metrics_summary["items_with_errors"])
        
        # Save intermediate metrics
        save_intermediate_metrics(total_metrics, output_dir, description, key)
        
        # Save after each item is processed
        with open(output_file, "w") as f:
            json.dump(predicted_actions, f, indent=4)
            
        # Mark as processed
        processed_keys.add(key)
        
        # Update the overall progress bar
        overall_progress.update(1)
    
    # Close the progress bar
    overall_progress.close()
    
    # Final save with all metrics
    # Calculate final metrics if we haven't processed the last item
    if total_metrics["processed_items"] < len(spec):
        total_metrics["total_time"] = time.time() - total_metrics["start_time"]
        metrics_summary = {
            "id": "metrics_summary",
            "total_time_seconds": total_metrics["total_time"],
            "total_input_tokens": total_metrics["total_input_tokens"],
            "total_output_tokens": total_metrics["total_output_tokens"],
            "total_tokens": total_metrics["total_tokens"],
            "processed_items": total_metrics["processed_items"],
            "items_with_errors": total_metrics["items_with_errors"],
            "average_time_per_item": total_metrics["total_time"] / max(total_metrics["processed_items"], 1),
            "average_tokens_per_item": total_metrics["total_tokens"] / max(total_metrics["processed_items"], 1),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "Run not completed - partial metrics"
        }
        predicted_actions.append(metrics_summary)
    
    with open(output_file, "w") as f:
        json.dump(predicted_actions, f, indent=4)
        
    LOG.info(f"Completed processing {total_metrics['processed_items']} of {len(spec)} items for {description}")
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
        description="Two_Parts_Fully_UnSpecified_metrics_updated"
    )