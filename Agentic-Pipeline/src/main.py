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

def agentic(filename: str, instructions: List[str]):
    history = []
    actions = []
    functions = data.functions

    for instruction in instructions:
        validator = Validator(model=model, input_name=filename, history=history)

        result = validator.run(instruction, functions)
        while True:
            if not isinstance(result, ValidInstruction):
                if isinstance(result, InvalidInstruction):
                    res = result.error_message
                else:
                    res = result.question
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
        result = detector.run(instruction, functions)
        
        for structure_plan in result.structures:
            coder = Coder(model=model, input_name=filename, history=history)
            result = coder.run(structure_plan.plan, functions)
            
        builder = Builder(model=model, input_name=filename, history=history)
        result = builder.run(instruction, functions)
        history.append(Message(role=RoleType.ASSISTANT, content=result.message))
        actions.append(result.model_dump(by_alias=True, mode="json"))
        
    # Extract just the filename from the full path if it's a full path
    if os.path.isfile(filename):
        filename_short = os.path.basename(filename).split('.')[0]
    else:
        filename_short = filename
        
    with open(PATH["actions"].format(filename_short, model, "allinone_agentic"), "w") as f:
        json.dump(actions, f)

def agentic_mode(
    filename: str,
    instructions: List[str],
    silent_mode: bool = False
):
    history = []
    actions = []
    functions = data.functions
    cq_logs = []  # To log what was skipped due to CQ

    for instruction in instructions:
        validator = Validator(model=model, input_name=filename, history=history)
        result = validator.run(instruction, functions)

        while True:
            if not isinstance(result, ValidInstruction):
                # Log and skip if in silent_mode
                if silent_mode:
                    cq_logs.append({
                        "instruction": instruction,
                        "reason": result.error_message if isinstance(result, InvalidInstruction) else result.question
                    })
                    result = None
                    break
                else:
                    res = result.error_message if isinstance(result, InvalidInstruction) else result.question
                    ans = Prompt.ask(res)
                    result = validator.run(ans, functions)
            else:
                break

        # If it was skipped, move to next instruction
        if result is None or result.type == "message":
            continue

        instruction = result.instruction
        locator = Locator(model=model, input_name=filename, history=history)
        detector = Detector(model=model, input_name=filename, history=history)

        result = locator.run(instruction, functions)
        instruction = result.instruction
        result = detector.run(instruction, functions)

        for structure_plan in result.structures:
            coder = Coder(model=model, input_name=filename, history=history)
            result = coder.run(structure_plan.plan, functions)

        builder = Builder(model=model, input_name=filename, history=history)
        result = builder.run(instruction, functions)
        history.append(Message(role=RoleType.ASSISTANT, content=result.message))
        actions.append(result.model_dump(by_alias=True, mode="json"))

    # Final output filenames
    if os.path.isfile(filename):
        filename_short = os.path.basename(filename).split('.')[0]
    else:
        filename_short = filename

    out_path = PATH["actions"].format(filename_short, model, "allinone_agentic")
    with open(out_path, "w") as f:
        json.dump(actions, f)

    if silent_mode:
        cq_path = PATH["actions"].format(filename_short, model, "cq_logs")
        with open(cq_path, "w") as f:
            json.dump(cq_logs, f)


def agentic_final(
    filename: str,
    instructions: List[str],
    silent_mode: bool = False
) -> Tuple[List[dict], List[dict]]:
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
        result = detector.run(instruction, functions)

        for structure_plan in result.structures:
            coder = Coder(model=model, input_name=filename, history=history)
            result = coder.run(structure_plan.plan, functions)

        builder = Builder(model=model, input_name=filename, history=history)
        result = builder.run(instruction, functions)
        history.append(Message(role=RoleType.ASSISTANT, content=result.message))
        actions.append(result.model_dump(by_alias=True, mode="json"))

    #cleanup_intermediate_files()

    return actions, cq_logs

def one_prompt(filename: str, instructions: List[str]):
    # Start with primary model
    model = MODELS["primary"]
    print(f"Using {model} as the primary model")
    
    builder = Builder_allinone(model=model, input_name=filename, history=[])
    functions = data.functions
    actions = []
    
    for instruction in instructions:
        # Try with primary model first
        result = builder.run(instruction, functions)
        
        # Check if there was an error in the LLM API call
        if isinstance(result, dict) and "error" in result:
            LOG.error(f"Primary model ({model}) error: {result['error']}")
            print(f"Error with {model}: {result['error']}")
            
            # Try fallback model if primary fails
            if MODELS["fallback"] and MODELS["fallback"] != model:
                fallback_model = MODELS["fallback"]
                print(f"Trying fallback model: {fallback_model}")
                
                # Create new builder with fallback model
                fallback_builder = Builder_allinone(model=fallback_model, input_name=filename, history=[])
                fallback_result = fallback_builder.run(instruction, functions)
                
                if isinstance(fallback_result, dict) and "error" in fallback_result:
                    LOG.error(f"Fallback model ({fallback_model}) also failed: {fallback_result['error']}")
                    print(f"Fallback model also failed: {fallback_result['error']}")
                    continue
                else:
                    # Fallback succeeded, use this result
                    result = fallback_result
                    print(f"Successfully used fallback model {fallback_model}")
            else:
                # No fallback available or fallback is same as primary
                continue
            
        while True:
            if isinstance(result, InvalidInstruction):
                res = result.error_message
            elif isinstance(result, Clarification):
                res = result.question
            else:
                break
            ans = Prompt.ask(res)
            result = builder.run(ans, functions)
        
        # Only append valid results
        if not isinstance(result, dict) or "error" not in result:
            actions.append(result.model_dump(by_alias=True, mode="json"))
    
    # Extract just the filename from the full path if it's a full path
    if os.path.isfile(filename):
        filename_short = os.path.basename(filename).split('.')[0]
    else:
        filename_short = filename
        
    with open("/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Coreli-Agentic/coreli/src/data/outputs/moroccan_claude_allinone_claude.json", "w") as f:
        json.dump(actions, f, indent=4)
    #with open(PATH["actions"].format(filename_short, model, "allinone_claude"), "w") as f:
    #    json.dump(actions, f, indent=4)



if __name__ == "__main__":
    #filename = "A"
    filename = "/Users/sbhar/Riju/PhDCode/CoreliHyBrid/Honest-Coreli/clean_code/data/Task-3/i_data/moroccan.json"
    #filename = "moroccan"
    instructions = load_conversation(filename)
    """
    Color Omission :- 
    1. Place a red nut at the third row, fifth column of the board. Place a screw at the third row, fifth column of the board
    """
    #instructions = ['place black nut 3 5 1.\nPlace a screw at the third row, fifth column of the board']
    #print(instructions)
    one_prompt(filename, instructions)
    #actions, cq_logs = agentic_final(filename=filename, instructions=instructions,silent_mode=True)
    #print(f"Actions: {actions}")
    #print(f"CQ Logs: {cq_logs}")
