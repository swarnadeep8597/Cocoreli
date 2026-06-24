import json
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
import time
import datetime
# Define models with fallbacks
MODELS = {
    "primary": "CLAUDE",
    "fallback": "ollama"  # Local fallback model
}
model = "LLAMA"

# Create necessary directories
os.makedirs("data/outputs", exist_ok=True)
os.makedirs("data/inputs", exist_ok=True)
os.makedirs("data/metrics", exist_ok=True)  # Directory for metrics logs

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

def log_metrics(metrics: Dict[str, Any], description: str, key: str = None):
    """
    Log metrics (tokens, time) to a separate file
    
    Args:
        metrics: Dictionary containing metrics like input_tokens, output_tokens, processing_time
        description: Description/name of the task
        key: Optional identifier for the specific item being processed
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    #metrics_file = f"data/metrics/{description}_metrics.jsonl"
    metrics_file = f"/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Honest-Coreli/clean_code/data/Task-4/o_data/output_agentic_2/{description}_metrics.jsonl"
    
    # Add timestamp and key to metrics
    metrics_entry = {
        "timestamp": timestamp,
        "description": description
    }
    
    if key:
        metrics_entry["id"] = key
    
    # Add all provided metrics
    metrics_entry.update(metrics)
    
    # Append to the metrics file
    with open(metrics_file, "a") as f:
        f.write(json.dumps(metrics_entry) + "\n")
    
    LOG.info(f"Logged metrics for {description}" + (f" item {key}" if key else ""))

def get_agentic_llama_70b_results_original(filename="dummy", instructions="dummy", silent_mode=False):
    """
    Processes a batch of instructions with or without interactivity.
    
    Returns:
        actions: List of output JSONs per instruction (even if underspecified)
        cq_logs: List of clarifications that were skipped (empty if not in silent_mode)
        metrics: Dictionary containing token counts and processing time
    """
    history = []
    actions = []
    functions = data.functions
    cq_logs = []
    
    # Initialize metrics
    metrics = {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "num_instructions": len(instructions)
    }
    
    # Start timing
    start_time = time.time()

    for instruction in instructions:
        # Track tokens for each step
        instruction_start_time = time.time()
        instruction_input_tokens = len(instruction.split())  # Simple approximation
        instruction_output_tokens = 0
        
        validator = Validator(model=model, input_name=filename, history=history)
        result = validator.run(instruction, functions)
        
        # Track validator tokens (approximation)
        if hasattr(result, 'instruction'):
            instruction_input_tokens += len(result.instruction.split())
        if hasattr(result, 'error_message'):
            instruction_output_tokens += len(result.error_message.split())
        if hasattr(result, 'question'):
            instruction_output_tokens += len(result.question.split())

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
                    instruction_input_tokens += len(ans.split())
                    result = validator.run(ans, functions)
                    # Track additional tokens
                    if hasattr(result, 'instruction'):
                        instruction_input_tokens += len(result.instruction.split())
                    if hasattr(result, 'error_message'):
                        instruction_output_tokens += len(result.error_message.split())
                    if hasattr(result, 'question'):
                        instruction_output_tokens += len(result.question.split())
            else:
                break

        if result.type == "message":
            continue

        instruction = result.instruction
        locator = Locator(model=model, input_name=filename, history=history)
        #detector = Detector(model=model, input_name=filename, history=history)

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
        
        # Track builder output tokens
        if hasattr(result, 'message'):
            instruction_output_tokens += len(result.message.split())
        
        # Calculate time for this instruction
        instruction_time = time.time() - instruction_start_time
        
        # Add to total metrics
        metrics["total_input_tokens"] += instruction_input_tokens
        metrics["total_output_tokens"] += instruction_output_tokens
        metrics["total_time"] += instruction_time

    # Calculate total processing time
    metrics["total_time"] = time.time() - start_time
    
    #cleanup_intermediate_files()

    return actions, cq_logs, metrics


def get_agentic_llama_70b_results(filename="dummy", instructions="dummy", silent_mode=False):
    history = []
    actions = []
    functions = data.functions
    cq_logs = []

    metrics = {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "num_instructions": len(instructions)
    }

    start_time = time.time()

    for instruction in instructions:
        instruction_start_time = time.time()

        validator = Validator(model=model, input_name=filename, history=history)
        result, usage = validator.run(instruction, functions)

        # Convert usage to consistent metric names
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)

        # Clarification loop
        while not isinstance(result, ValidInstruction):
            if silent_mode:
                cq_logs.append({
                    "Instruction": instruction,
                    "cq": getattr(result, "error_message", getattr(result, "question", None))
                })
                result = ValidInstruction(instruction=instruction, type="default")
                break
            else:
                res = getattr(result, "error_message", getattr(result, "question", None))
                ans = Prompt.ask(res)
                input_tokens += len(ans.split())
                result, usage = validator.run(ans, functions)
                input_tokens += usage.get("prompt_tokens", 0)
                output_tokens += usage.get("completion_tokens", 0)

        if getattr(result, "type", None) == "message":
            continue

        metrics["total_input_tokens"] += input_tokens
        metrics["total_output_tokens"] += output_tokens

        # Locator step
        instruction = result.instruction
        locator = Locator(model=model, input_name=filename, history=history)
        result, usage = locator.run(instruction, functions)

        # Track locator usage
        metrics["total_input_tokens"] += usage.get("prompt_tokens", 0)
        metrics["total_output_tokens"] += usage.get("completion_tokens", 0)

        if not hasattr(result, "instruction"):
            raise AttributeError("Builder step failed: locator result has no 'instruction' attribute.")

        # Builder step
        instruction = result.instruction
        builder = Builder(model=model, input_name=filename, history=history)
        result_obj, usage = builder.run(instruction, functions)

        history.append(Message(role=RoleType.ASSISTANT, content=result_obj.message))
        actions.append(result_obj.model_dump(by_alias=True, mode="json"))

        # Track builder usage
        metrics["total_input_tokens"] += usage.get("prompt_tokens", 0)
        metrics["total_output_tokens"] += usage.get("completion_tokens", 0)

        metrics["total_time"] += time.time() - instruction_start_time

    metrics["total_time"] = time.time() - start_time
    return actions, cq_logs, metrics


def get_agentic_llama_70b_results_bad_4(filename="dummy", instructions="dummy", silent_mode=False):
    history = []
    actions = []
    functions = data.functions
    cq_logs = []

    metrics = {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "num_instructions": len(instructions)
    }

    start_time = time.time()

    for instruction in instructions:
        instruction_start_time = time.time()

        # === Validator Step ===
        validator = Validator(model=model, input_name=filename, history=history)
        result = validator.run(instruction, functions)

        validator_input_tokens = len(instruction.split())
        validator_output_tokens = 0

        if hasattr(result, 'instruction'):
            validator_input_tokens += len(result.instruction.split())
        if hasattr(result, 'error_message'):
            validator_output_tokens += len(result.error_message.split())
        if hasattr(result, 'question'):
            validator_output_tokens += len(result.question.split())

        # Clarification loop
        while not isinstance(result, ValidInstruction):
            if silent_mode:
                cq_logs.append({
                    "Instruction": instruction,
                    "cq": result.error_message if hasattr(result, "error_message") else getattr(result, "question", None)
                })
                result = ValidInstruction(instruction=instruction, type="default")
                break
            else:
                res = result.error_message if hasattr(result, "error_message") else getattr(result, "question", None)
                ans = Prompt.ask(res)
                validator_input_tokens += len(ans.split())
                result = validator.run(ans, functions)
                if hasattr(result, 'instruction'):
                    validator_input_tokens += len(result.instruction.split())
                if hasattr(result, 'error_message'):
                    validator_output_tokens += len(result.error_message.split())
                if hasattr(result, 'question'):
                    validator_output_tokens += len(result.question.split())

        if result.type == "message":
            continue

        metrics["total_input_tokens"] += validator_input_tokens
        metrics["total_output_tokens"] += validator_output_tokens

        # === Locator Step ===
        if not hasattr(result, "instruction"):
            raise AttributeError(f"Validator step failed: result has no 'instruction' attribute.")
        instruction = result.instruction

        locator = Locator(model=model, input_name=filename, history=history)
        locator_result, locator_usage = locator.run(instruction, functions)

        if not hasattr(locator_result, "instruction"):
            raise AttributeError(f"Locator step failed: locator result has no 'instruction' attribute.")
        instruction = locator_result.instruction
        result = locator_result

        metrics["total_input_tokens"] += locator_usage.get("prompt_tokens", 0)
        metrics["total_output_tokens"] += locator_usage.get("completion_tokens", 0)

        # === Builder Step ===
        builder = Builder(model=model, input_name=filename, history=history)
        builder_result, builder_usage = builder.run(instruction, functions)

        if not hasattr(builder_result, "message"):
            raise AttributeError(f"Builder step failed: builder result has no 'message' attribute.")

        history.append(Message(role=RoleType.ASSISTANT, content=builder_result.message))
        actions.append(builder_result.model_dump(by_alias=True, mode="json"))

        #metrics["total_input_tokens"] += builder_usage.get("prompt_tokens", 0)
        #metrics["total_output_tokens"] += builder_usage.get("completion_tokens", 0)

        metrics["total_input_tokens"] += builder_usage.get("input_tokens", 0)
        metrics["total_output_tokens"] += builder_usage.get("output_tokens", 0)

        metrics["total_time"] += time.time() - instruction_start_time

    metrics["total_time"] = time.time() - start_time
    return actions, cq_logs, metrics


def get_agentic_llama_70b_results_bad_3(filename="dummy", instructions="dummy", silent_mode=False):
    """
    Processes a batch of instructions with or without interactivity.

    Returns:
        actions: List of output JSONs per instruction (even if underspecified)
        cq_logs: List of clarifications that were skipped (empty if not in silent_mode)
        metrics: Dictionary containing token counts and processing time
    """
    history = []
    actions = []
    functions = data.functions
    cq_logs = []

    metrics = {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "num_instructions": len(instructions)
    }

    start_time = time.time()

    for instruction in instructions:
        instruction_start_time = time.time()

        # ===== Validator step =====
        validator = Validator(model=model, input_name=filename, history=history)
        result = validator.run(instruction, functions)

        validator_input_tokens = len(instruction.split())
        validator_output_tokens = 0

        if hasattr(result, 'instruction'):
            validator_input_tokens += len(result.instruction.split())
        if hasattr(result, 'error_message'):
            validator_output_tokens += len(result.error_message.split())
        if hasattr(result, 'question'):
            validator_output_tokens += len(result.question.split())

        # ===== Clarification loop =====
        while not isinstance(result, ValidInstruction):
            if silent_mode:
                cq_logs.append({
                    "Instruction": instruction,
                    "cq": getattr(result, "error_message", getattr(result, "question", None))
                })
                result = ValidInstruction(instruction=instruction, type="default")
                break
            else:
                res = getattr(result, "error_message", getattr(result, "question", None))
                ans = Prompt.ask(res)
                validator_input_tokens += len(ans.split())
                result = validator.run(ans, functions)

                if hasattr(result, 'instruction'):
                    validator_input_tokens += len(result.instruction.split())
                if hasattr(result, 'error_message'):
                    validator_output_tokens += len(result.error_message.split())
                if hasattr(result, 'question'):
                    validator_output_tokens += len(result.question.split())

        if hasattr(result, "type") and result.type == "message":
            continue

        metrics["total_input_tokens"] += validator_input_tokens
        metrics["total_output_tokens"] += validator_output_tokens

        """
        # ===== Locator step =====
        if not hasattr(result, "instruction"):
            raise AttributeError(f"Locator step failed: result has no 'instruction' attribute.")
        instruction = result.instruction

        locator = Locator(model=model, input_name=filename, history=history)
        result = locator.run(instruction, functions)

        if not hasattr(result, "instruction"):
            raise AttributeError(f"Builder step failed: locator result has no 'instruction' attribute.")
        instruction = result.instruction

        # ===== Builder step =====
        builder = Builder(model=model, input_name=filename, history=history)
        result_obj, usage = builder.run(instruction, functions)  # unpack safely
        """

        # ===== Locator step =====
        if not hasattr(result, "instruction"):
            raise AttributeError(f"Validator step failed: result has no 'instruction' attribute.")
        instruction = result.instruction

        locator = Locator(model=model, input_name=filename, history=history)
        locator_result = locator.run(instruction, functions)

        if not hasattr(locator_result, "instruction"):
            raise AttributeError(f"Locator step failed: locator result has no 'instruction' attribute.")
        instruction = locator_result.instruction

        # ===== Builder step =====
        builder = Builder(model=model, input_name=filename, history=history)
        result_obj, usage = builder.run(instruction, functions)  # safe unpack

        history.append(Message(role=RoleType.ASSISTANT, content=result_obj.message))
        actions.append(result_obj.model_dump(by_alias=True, mode="json"))

        metrics["total_input_tokens"] += usage.get("prompt_tokens", 0)
        metrics["total_output_tokens"] += usage.get("completion_tokens", 0)
        metrics["total_time"] += time.time() - instruction_start_time

    metrics["total_time"] = time.time() - start_time
    return actions, cq_logs, metrics


def get_agentic_llama_70b_results_bad_2(filename="dummy", instructions="dummy", silent_mode=False):
    history = []
    actions = []
    functions = data.functions
    cq_logs = []

    metrics = {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "num_instructions": len(instructions)
    }

    start_time = time.time()

    for instruction in instructions:
        instruction_start_time = time.time()

        validator = Validator(model=model, input_name=filename, history=history)
        result = validator.run(instruction, functions)

        validator_input_tokens = len(instruction.split())
        validator_output_tokens = 0

        if hasattr(result, 'instruction'):
            validator_input_tokens += len(result.instruction.split())
        if hasattr(result, 'error_message'):
            validator_output_tokens += len(result.error_message.split())
        if hasattr(result, 'question'):
            validator_output_tokens += len(result.question.split())

        # Clarification loop
        while not isinstance(result, ValidInstruction):
            if silent_mode:
                cq_logs.append({
                    "Instruction": instruction,
                    "cq": result.error_message if hasattr(result, "error_message") else getattr(result, "question", None)
                })
                result = ValidInstruction(instruction=instruction, type="default")
                break
            else:
                res = result.error_message if hasattr(result, "error_message") else getattr(result, "question", None)
                ans = Prompt.ask(res)
                validator_input_tokens += len(ans.split())
                result = validator.run(ans, functions)
                if hasattr(result, 'instruction'):
                    validator_input_tokens += len(result.instruction.split())
                if hasattr(result, 'error_message'):
                    validator_output_tokens += len(result.error_message.split())
                if hasattr(result, 'question'):
                    validator_output_tokens += len(result.question.split())

        if result.type == "message":
            continue

        metrics["total_input_tokens"] += validator_input_tokens
        metrics["total_output_tokens"] += validator_output_tokens

        # Locator step
        instruction = result.instruction
        locator = Locator(model=model, input_name=filename, history=history)
        result = locator.run(instruction, functions)

        # Builder step
        instruction = result.instruction
        builder = Builder(model=model, input_name=filename, history=history)
        result_obj, usage = builder.run(instruction, functions)  # now safe unpack

        history.append(Message(role=RoleType.ASSISTANT, content=result_obj.message))
        actions.append(result_obj.model_dump(by_alias=True, mode="json"))

        metrics["total_input_tokens"] += usage.get("prompt_tokens", 0)
        metrics["total_output_tokens"] += usage.get("completion_tokens", 0)
        metrics["total_time"] += time.time() - instruction_start_time

    metrics["total_time"] = time.time() - start_time
    return actions, cq_logs, metrics


def get_agentic_llama_70b_results_bad(filename="dummy", instructions="dummy", silent_mode=False):
    """
    Processes a batch of instructions with or without interactivity.

    Returns:
        actions: List of output JSONs per instruction (even if underspecified)
        cq_logs: List of clarifications that were skipped (empty if not in silent_mode)
        metrics: Dictionary containing token counts and processing time
    """
    history = []
    actions = []
    functions = data.functions
    cq_logs = []

    # Initialize metrics
    metrics = {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "num_instructions": len(instructions)
    }

    # Start timing
    start_time = time.time()

    for instruction in instructions:
        instruction_start_time = time.time()

        validator = Validator(model=model, input_name=filename, history=history)
        result = validator.run(instruction, functions)

        # Track tokens from validator if available
        validator_input_tokens = len(instruction.split())
        validator_output_tokens = 0
        if hasattr(result, 'instruction'):
            validator_input_tokens += len(result.instruction.split())
        if hasattr(result, 'error_message'):
            validator_output_tokens += len(result.error_message.split())
        if hasattr(result, 'question'):
            validator_output_tokens += len(result.question.split())

        # Track clarifications
        while not isinstance(result, ValidInstruction):
            if silent_mode:
                cq_logs.append({
                    "Instruction": instruction,
                    "cq": result.error_message if isinstance(result, InvalidInstruction) else result.question
                })
                result = ValidInstruction(instruction=instruction, type="default")
                break
            else:
                res = result.error_message if isinstance(result, InvalidInstruction) else result.question
                ans = Prompt.ask(res)
                validator_input_tokens += len(ans.split())
                result = validator.run(ans, functions)
                if hasattr(result, 'instruction'):
                    validator_input_tokens += len(result.instruction.split())
                if hasattr(result, 'error_message'):
                    validator_output_tokens += len(result.error_message.split())
                if hasattr(result, 'question'):
                    validator_output_tokens += len(result.question.split())

        if result.type == "message":
            continue

        metrics["total_input_tokens"] += validator_input_tokens
        metrics["total_output_tokens"] += validator_output_tokens

        # Locator step
        instruction = result.instruction
        locator = Locator(model=model, input_name=filename, history=history)
        result = locator.run(instruction, functions)

        # Builder step
        instruction = result.instruction
        builder = Builder(model=model, input_name=filename, history=history)
        result, usage = builder.run(instruction, functions)  # now returns usage dict

        history.append(Message(role=RoleType.ASSISTANT, content=result.message))
        actions.append(result.model_dump(by_alias=True, mode="json"))

        # Add builder usage tokens
        metrics["total_input_tokens"] += usage.get("prompt_tokens", 0)
        metrics["total_output_tokens"] += usage.get("completion_tokens", 0)

        # Add time taken
        metrics["total_time"] += time.time() - instruction_start_time

    # Final total time
    metrics["total_time"] = time.time() - start_time

    return actions, cq_logs, metrics


def get_output(underspecified_input_path,description="Color_Omission"):
    with open(underspecified_input_path, "r") as f:
        un_spec = json.load(f)
    
    predicted_actions = []
    
    # Initialize overall metrics
    overall_metrics = {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "total_items_processed": 0
    }
    
    # Start timing the entire process
    overall_start_time = time.time()
    
    for key in tqdm(un_spec, desc=description):
        # Start timing this item
        item_start_time = time.time()
        item_metrics = {
            "input_tokens": 0,
            "output_tokens": 0,
            "processing_time": 0
        }
        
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
        
        # Get metrics from first instruction
        if len(first_output) > 2:
            first_metrics = first_output[2]
            item_metrics["input_tokens"] += first_metrics.get("total_input_tokens", 0)
            item_metrics["output_tokens"] += first_metrics.get("total_output_tokens", 0)
            item_metrics["processing_time"] += first_metrics.get("total_time", 0)
        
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
        
        # Get metrics from second instruction
        if len(second_output) > 2:
            second_metrics = second_output[2]
            item_metrics["input_tokens"] += second_metrics.get("total_input_tokens", 0)
            item_metrics["output_tokens"] += second_metrics.get("total_output_tokens", 0)
            item_metrics["processing_time"] += second_metrics.get("total_time", 0)
        
        #second_place_actions = format_actions_as_strings(second_output)
        second_place_actions = second_output
        
        # Calculate total time for this item
        item_metrics["processing_time"] = time.time() - item_start_time
        
        predicted_actions.append(
            {
                "first_string": first_instruction,
                "first_place_actions": first_place_actions,
                "second_string": second_instruction,
                "second_place_actions": second_place_actions
            }
        )
        
        # Log metrics for this item
        log_metrics(item_metrics, description, key)
        
        # Update overall metrics
        overall_metrics["total_input_tokens"] += item_metrics["input_tokens"]
        overall_metrics["total_output_tokens"] += item_metrics["output_tokens"]
        overall_metrics["total_time"] += item_metrics["processing_time"]
        overall_metrics["total_items_processed"] += 1

    # Calculate total processing time
    overall_metrics["total_time"] = time.time() - overall_start_time
    
    # Log overall metrics
    log_metrics(overall_metrics, f"{description}_overall")
    
    # Save results
    with open(f"/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli-Agentic/coreli/src/data/actual_ouputs/{description}_data_llama_agentic.json", "w") as f:
        json.dump(predicted_actions, f, indent=4)
        
    LOG.info(f"Completed processing {len(predicted_actions)} items for {description}")

def get_output_two_fully_specified_instructions_original(specified_input_path,description="Two_Parts_Fully_Specified"):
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
    
    # Initialize overall metrics
    overall_metrics = {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "total_items_processed": 0
    }
    
    # Start timing the entire process
    overall_start_time = time.time()
    
    # Process each item
    for key in tqdm(spec, desc=f"Processing {description} Items", position=1, leave=False):
        # Skip if we've already processed this key
        if key in processed_keys:
            LOG.info(f"Skipping already processed key: {key}")
            continue
            
        # Start timing this item
        item_start_time = time.time()
        item_metrics = {
            "input_tokens": 0,
            "output_tokens": 0,
            "processing_time": 0
        }
            
        input_string = spec[key]['Instruction']
        instrction_parts = input_string.split(".")
        actual_first_instruction = instrction_parts[0].strip()
        actual_second_instruction = instrction_parts[1].strip()
        #first_instruction = instrction_parts[0].strip() + " " + "The part should be placed at ground level."
        first_instruction = instrction_parts[0].strip() + " "
        second_instruction = instrction_parts[1].strip()
        
        print(f"First instruction: {first_instruction}")
        #print(f"Second instruction: {second_instruction}")
        #return
        
        # Error handling for first instruction
        try:
            first_output = get_agentic_llama_70b_results(
                instructions=[first_instruction], 
                silent_mode=True
            )
            first_cq = first_output[1] if len(first_output) > 1 else []
            
            # Get metrics from first instruction
            if len(first_output) > 2:
                first_metrics = first_output[2]
                item_metrics["input_tokens"] += first_metrics.get("total_input_tokens", 0)
                item_metrics["output_tokens"] += first_metrics.get("total_output_tokens", 0)
                item_metrics["processing_time"] += first_metrics.get("total_time", 0)
            
            # Process the first output
            try:
                print(f"First output: {first_output}")
                print(format_place_actions(first_output))
                return
                first_place_actions = format_place_actions(first_output)
            except Exception as e:
                LOG.error(f"Error formatting first place actions for key {key}: {str(e)}")
                first_place_actions = []
        except Exception as e:
            LOG.error(f"Error processing first instruction for key {key}: {str(e)}")
            first_output = ([], [], {"total_input_tokens": 0, "total_output_tokens": 0, "total_time": 0})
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
            
            # Get metrics from second instruction
            if len(second_output) > 2:
                second_metrics = second_output[2]
                item_metrics["input_tokens"] += second_metrics.get("total_input_tokens", 0)
                item_metrics["output_tokens"] += second_metrics.get("total_output_tokens", 0)
                item_metrics["processing_time"] += second_metrics.get("total_time", 0)
            
            # Process the second output
            try:
                second_place_actions = format_place_actions(second_output)
            except Exception as e:
                LOG.error(f"Error formatting second place actions for key {key}: {str(e)}")
                second_place_actions = []
        except Exception as e:
            LOG.error(f"Error processing second instruction for key {key}: {str(e)}")
            second_output = ([], [], {"total_input_tokens": 0, "total_output_tokens": 0, "total_time": 0})
            second_place_actions = []
            second_cq = []
            
        # Calculate total time for this item
        item_metrics["processing_time"] = time.time() - item_start_time
        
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
        
        # Log metrics for this item
        log_metrics(item_metrics, description, key)
        
        # Update overall metrics
        overall_metrics["total_input_tokens"] += item_metrics["input_tokens"]
        overall_metrics["total_output_tokens"] += item_metrics["output_tokens"]
        overall_metrics["total_time"] += item_metrics["processing_time"]
        overall_metrics["total_items_processed"] += 1
            
        # Mark as processed
        processed_keys.add(key)
        
        # Update the overall progress bar
        overall_progress.update(1)
    
    # Close the progress bar
    overall_progress.close()
    
    # Calculate total processing time
    overall_metrics["total_time"] = time.time() - overall_start_time
    
    # Log overall metrics
    log_metrics(overall_metrics, f"{description}_overall")
    
    # Final save (redundant but ensures everything is saved)
    with open(output_file, "w") as f:
        json.dump(predicted_actions, f, indent=4)
        
    LOG.info(f"Completed processing {len(predicted_actions)} items for {description}")
    return predicted_actions





def get_output_two_fully_specified_instructions(specified_input_path, description="Two_Parts_Fully_Specified"):
    with open(specified_input_path, "r") as f:
        spec = json.load(f)

    output_dir = f"/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Honest-Coreli/clean_code/data/Task-4/o_data/output_agentic_2"
    os.makedirs(output_dir, exist_ok=True)

    output_file = f"{output_dir}/{description}_data_llama_agentic.json"

    # Load existing data if available
    if os.path.exists(output_file):
        with open(output_file, "r") as f:
            try:
                predicted_actions = json.load(f)
                if isinstance(predicted_actions, dict) and "results" in predicted_actions:
                    predicted_actions = predicted_actions["results"]
            except json.JSONDecodeError:
                predicted_actions = []
    else:
        predicted_actions = []

    processed_keys = {action.get("id", i) for i, action in enumerate(predicted_actions) if isinstance(action, dict)}

    overall_progress = tqdm(total=len(spec), desc=f"Overall {description} Progress", position=0)
    overall_progress.update(len(processed_keys))

    overall_metrics = {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "total_items_processed": 0
    }
    overall_start_time = time.time()

    for key in tqdm(spec, desc=f"Processing {description} Items", position=1, leave=False):
        if key in processed_keys:
            LOG.info(f"Skipping already processed key: {key}")
            continue

        item_start_time = time.time()
        item_metrics = {
            "input_tokens": 0,
            "output_tokens": 0,
            "processing_time": 0
        }

        input_string = spec[key]['Instruction']
        instr_parts = input_string.split(".")
        first_instruction = instr_parts[0].strip() + " "
        second_instruction = instr_parts[1].strip() if len(instr_parts) > 1 else ""

        # Process first instruction
        first_output, first_cq, first_metrics = get_agentic_llama_70b_results(
            filename=key, instructions=[first_instruction], silent_mode=True
        )
        item_metrics["input_tokens"] += first_metrics.get("total_input_tokens", 0)
        item_metrics["output_tokens"] += first_metrics.get("total_output_tokens", 0)
        item_metrics["processing_time"] += first_metrics.get("total_time", 0)

        try:
            first_place_actions = format_place_actions(first_output)
        except Exception as e:
            LOG.error(f"Error formatting first place actions for key {key}: {str(e)}")
            first_place_actions = []

        # Prepare second instruction
        second_input = (str(first_place_actions[0]) + "\n" if first_place_actions else "No actions from first instruction.\n") + second_instruction

        # Process second instruction
        second_output, second_cq, second_metrics = get_agentic_llama_70b_results(
            filename=key, instructions=[second_input], silent_mode=True
        )
        item_metrics["input_tokens"] += second_metrics.get("total_input_tokens", 0)
        item_metrics["output_tokens"] += second_metrics.get("total_output_tokens", 0)
        item_metrics["processing_time"] += second_metrics.get("total_time", 0)

        try:
            second_place_actions = format_place_actions(second_output)
        except Exception as e:
            LOG.error(f"Error formatting second place actions for key {key}: {str(e)}")
            second_place_actions = []

        # Record item results
        action = {
            "id": key,
            "first_string": first_instruction.strip(),
            "first_place_actions": first_place_actions,
            "first_cq": first_cq,
            "second_string": second_instruction.strip(),
            "second_cq": second_cq,
            "second_place_actions": second_place_actions
        }

        predicted_actions.append(action)

        with open(output_file, "w") as f:
            json.dump(predicted_actions, f, indent=4)

        log_metrics(item_metrics, description, key)

        overall_metrics["total_input_tokens"] += item_metrics["input_tokens"]
        overall_metrics["total_output_tokens"] += item_metrics["output_tokens"]
        overall_metrics["total_time"] += item_metrics["processing_time"]
        overall_metrics["total_items_processed"] += 1

        processed_keys.add(key)
        overall_progress.update(1)

    overall_progress.close()

    overall_metrics["total_time"] = time.time() - overall_start_time
    log_metrics(overall_metrics, f"{description}_overall")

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
    
    # Initialize overall metrics
    overall_metrics = {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time": 0,
        "total_items_processed": 0
    }
    
    # Start timing the entire process
    overall_start_time = time.time()
    
    for key in tqdm(un_spec, desc=description):
        # Start timing this item
        item_start_time = time.time()
        item_metrics = {
            "input_tokens": 0,
            "output_tokens": 0,
            "processing_time": 0
        }
        
        actual_input = un_spec[key]['Instruction']
        #first_instruction = un_spec[key]['Instruction'] + " " + "The part should be placed at ground level."
        first_instruction = un_spec[key]['Instruction']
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
        
        # Get metrics from instruction
        if len(first_output) > 2:
            first_metrics = first_output[2]
            item_metrics["input_tokens"] += first_metrics.get("total_input_tokens", 0)
            item_metrics["output_tokens"] += first_metrics.get("total_output_tokens", 0)
            item_metrics["processing_time"] += first_metrics.get("total_time", 0)
        
        #first_output = un_spec[key]['gold']
        #print(f"First output: {first_output}")
        #print('--------------------------------')
        #print(f"First instruction: {first_instruction}")
        #return
        
        # Calculate total time for this item
        item_metrics["processing_time"] = time.time() - item_start_time
        
        predicted_actions.append(
            {
                "first_string": actual_input,
                "first_place_actions": first_output,
                "true_output": true_output
            }
        )
        
        # Log metrics for this item
        log_metrics(item_metrics, description, key)
        
        # Update overall metrics
        overall_metrics["total_input_tokens"] += item_metrics["input_tokens"]
        overall_metrics["total_output_tokens"] += item_metrics["output_tokens"]
        overall_metrics["total_time"] += item_metrics["processing_time"]
        overall_metrics["total_items_processed"] += 1
    
    # Calculate total processing time
    overall_metrics["total_time"] = time.time() - overall_start_time
    
    # Log overall metrics
    log_metrics(overall_metrics, f"{description}_overall")
    
    #return
    with open("/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli-Clean/ENVIRONMENT/CQ/data/single_parts/outputs_agentic/bridge_part_fully_specified_data_llama_agentic.json", "w") as f:
        json.dump(predicted_actions, f, indent=4)
        
    LOG.info(f"Completed processing {len(predicted_actions)} items for {description}")
    
    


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
        specified_input_path="/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Honest-Coreli/clean_code/data/Task-4/i_data/multi_turn_2_part_data_small.json",
        description="Two_Parts_Small_2"
    )