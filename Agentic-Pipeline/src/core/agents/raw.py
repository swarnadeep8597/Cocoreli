from datetime import datetime
from typing import List, Union, Dict, Any, Optional
from core import prompts
from core.models import Build, Clarification, DetectionResponse, InvalidInstruction, PythonFunction, Structure, StructurePlan, ValidInstruction, ValidationResponse, AgentType, Conversation, Message, RoleType
from utils.llm import chat, parse_response
import config
import json
import structlog
import os
import time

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

class CoreliAgent:
    def __init__(self, agent_type: AgentType, prompt: str, model: str, input_name: str, history: List[Message]):
        self.agent_type = agent_type.value
        self.input_name = input_name
        # Extract just the filename from the full path if it's a full path
        if os.path.isfile(input_name):
            self.input_name_short = os.path.basename(input_name).split('.')[0]
        else:
            self.input_name_short = input_name
        self.name = agent_type.value
        self.prompt = prompt
        self.model = model
        self.conversation = Conversation(
            messages=[Message(role=RoleType.SYSTEM, content=self.prompt)]
        )
        self.conversation.messages.extend(history)
        self.metrics: Dict[str, Any] = {}

    def run(self, messages, functions):
        LOG.info("Agent started", agent=self.name)

        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        start_time = time.time()

        try:
            # Create directories if they don't exist
            os.makedirs(os.path.dirname(PATH["prompt"].format(
                self.input_name_short, self.model, self.agent_type, current_time
            )), exist_ok=True)
            
            with open(
                PATH["prompt"].format(
                    self.input_name_short, self.model, self.agent_type, current_time
                ),
                "w",
            ) as f:
                json.dump(messages, f)

            # The updated chat function now returns metrics as the third return value
            res, calls, metrics = chat(messages, self.model, functions)
            self.metrics = metrics

            # Log metrics
            LOG.info("LLM call metrics", 
                agent=self.name,
                duration_seconds=metrics["duration_seconds"],
                input_tokens=metrics["input_tokens"],
                output_tokens=metrics["output_tokens"],
                total_tokens=metrics["total_tokens"]
            )

            # Check if there was an error
            if isinstance(res, str) and res.startswith('{"error":'):
                error_data = json.loads(res)
                LOG.error(f"Error in LLM API call: {error_data.get('error')}", agent=self.name)
                return error_data

            if res:
                os.makedirs(os.path.dirname(PATH["res_raw"].format(
                    self.input_name_short, self.model, self.agent_type, current_time
                )), exist_ok=True)
                
                with open(
                    PATH["res_raw"].format(
                        self.input_name_short, self.model, self.agent_type, current_time
                    ),
                    "w",
                ) as f:
                    f.write(res)
                    
                try:
                    parsed_res = parse_response(res)
                    
                    # Add metrics to the response if it's a dictionary
                    if isinstance(parsed_res, dict):
                        parsed_res["_metrics"] = self.metrics
                    
                    res = parsed_res
                except Exception as e:
                    LOG.error(f"Error parsing response: {str(e)}", agent=self.name)
                    return {"error": f"Error parsing response: {str(e)}", "status": "error", "_metrics": self.metrics}

                with open(
                    PATH["res_json"].format(
                        self.input_name_short, self.model, self.agent_type, current_time
                    ),
                    "w",
                ) as f:
                    json.dump(res, f)

            if calls:
                with open(
                    PATH["res_call"].format(
                        self.input_name_short, self.model, self.agent_type, current_time
                    ),
                    "w",
                ) as f:
                    for call in calls:
                        f.write(call.function.name + "(" + call.function.arguments + ")\n")

            # Add total agent runtime to metrics
            self.metrics["total_agent_runtime"] = time.time() - start_time
            LOG.info("Agent finished", 
                agent=self.name, 
                total_runtime=self.metrics["total_agent_runtime"]
            )
            
            return res
        except Exception as e:
            LOG.error(f"Error in agent run: {str(e)}", agent=self.name)
            self.metrics["total_agent_runtime"] = time.time() - start_time
            return {"error": f"Error in agent run: {str(e)}", "status": "error", "_metrics": self.metrics}

class Validator_original(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.VALIDATOR, prompts.get_validation, model, input_name, history)

    def run(self, instruction: str, functions) -> ValidationResponse:
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]
        
        res = super().run(messages, functions)
        LOG.info(res, agent="validator")
        
        if res["status"] == "invalid":
            self.conversation.messages.append(
                Message(role=RoleType.ASSISTANT, content=res["error_message"])
            )
            return InvalidInstruction(error_message=res["error_message"])
        elif res["status"] == "ambiguous":
            self.conversation.messages.append(
                Message(role=RoleType.ASSISTANT, content=res["clarification"])
            )
            return Clarification(question=res["clarification"])
        else:
            return ValidInstruction(
                instruction=res["validated_instruction"], type=res["status"]
            )




class Validator(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.VALIDATOR, prompts.get_validation, model, input_name, history)

    def run(self, instruction: str, functions) -> tuple[ValidationResponse, dict]:
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]
        
        res = super().run(messages, functions)
        LOG.info(res, agent="validator")

        usage = res.get("usage", {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        })

        status = res.get("status", "invalid")

        if status == "invalid":
            err_msg = res.get("error_message", "Unknown error")
            self.conversation.messages.append(
                Message(role=RoleType.ASSISTANT, content=err_msg)
            )
            return InvalidInstruction(error_message=err_msg), usage

        elif status == "ambiguous":
            clarification = res.get("clarification", "Clarification required")
            self.conversation.messages.append(
                Message(role=RoleType.ASSISTANT, content=clarification)
            )
            return Clarification(question=clarification), usage

        else:
            validated_instruction = res.get("validated_instruction", "")
            return ValidInstruction(
                instruction=validated_instruction, type=status
            ), usage


class Validator_bad(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.VALIDATOR, prompts.get_validation, model, input_name, history)

    def run(self, instruction: str, functions) -> tuple[ValidationResponse, dict]:
        """
        Runs the validator agent on the given instruction.

        Returns:
            (ValidationResponse, usage_dict)
            where usage_dict contains prompt_tokens, completion_tokens, total_tokens.
        """
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]
        
        # res now expected to include OpenAI-style response with "usage"
        res = super().run(messages, functions)
        LOG.info(res, agent="validator")

        # Extract token usage if available
        usage = res.get("usage", {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        })

        # Build the structured response
        if res["status"] == "invalid":
            self.conversation.messages.append(
                Message(role=RoleType.ASSISTANT, content=res["error_message"])
            )
            return InvalidInstruction(error_message=res["error_message"]), usage

        elif res["status"] == "ambiguous":
            self.conversation.messages.append(
                Message(role=RoleType.ASSISTANT, content=res["clarification"])
            )
            return Clarification(question=res["clarification"]), usage

        else:
            return ValidInstruction(
                instruction=res["validated_instruction"], type=res["status"]
            ), usage






class Locator_Original(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.LOCATOR, prompts.get_locations, model, input_name, history)

    def run(self, instruction: str, functions) -> ValidInstruction:
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]
        res = super().run(messages, functions)
        LOG.info(res, agent="locator")
        
        self.conversation.messages.append(
            Message(role=RoleType.ASSISTANT, content=res["instruction"])
        )
        return ValidInstruction(instruction=res["instruction"])
    

class Locator(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.LOCATOR, prompts.get_locations, model, input_name, history)

    def run(self, instruction: str, functions) -> tuple[ValidInstruction, dict]:
        """
        Runs the locator agent on the given instruction.

        Returns:
            (ValidInstruction, usage_dict)
            where usage_dict contains prompt_tokens, completion_tokens, total_tokens.
        """
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )

        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]

        res = super().run(messages, functions)
        LOG.info(res, agent="locator")

        usage = res.get("usage", {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        })

        self.conversation.messages.append(
            Message(role=RoleType.ASSISTANT, content=res.get("instruction", ""))
        )

        return ValidInstruction(instruction=res.get("instruction", "")), usage



class Locator_bad(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.LOCATOR, prompts.get_locations, model, input_name, history)

    def run(self, instruction: str, functions) -> tuple[ValidInstruction, dict]:
        """
        Runs the locator agent on the given instruction.

        Returns:
            (ValidInstruction, usage_dict)
            where usage_dict contains prompt_tokens, completion_tokens, total_tokens.
        """
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]

        # Run and capture usage
        res = super().run(messages, functions)
        LOG.info(res, agent="locator")

        # Extract token usage if available
        usage = res.get("usage", {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        })

        # Append assistant response
        self.conversation.messages.append(
            Message(role=RoleType.ASSISTANT, content=res.get("instruction", ""))
        )

        return ValidInstruction(instruction=res.get("instruction", "")), usage

class Detector(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.DETECTOR, prompts.get_designs, model, input_name, history)

    def run(self, instruction: str, functions) -> DetectionResponse:
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]
        res = super().run(messages, functions)
        LOG.info(res, agent="detector")
        
        structures = [StructurePlan(**structure) for structure in res["structures"]]
        return DetectionResponse(structures=structures)

class Designer(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.DESIGNER, prompts.create_structure, model, input_name, history)

    def run(self, instruction: str, functions) -> Structure:
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]
        res = super().run(messages, functions)
        LOG.info(res, agent="designer")
        return Structure(**res)


class Coder(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.CODER, prompts.implement_structure, model, input_name, history)

    def run(self, instruction: str, functions) -> PythonFunction:
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]
        res = super().run(messages, functions)
        LOG.info(res, agent="coder")
        
        # Ensure the response has all required fields for PythonFunction
        if not isinstance(res, dict):
            try:
                res = json.loads(res)
            except json.JSONDecodeError:
                LOG.error("Failed to parse response as JSON", agent="coder")
                return PythonFunction(
                    name="error",
                    description="Failed to parse response",
                    parameters=[],
                    code=""
                )
        
        # Ensure all required fields are present
        required_fields = ["name", "description", "parameters", "code"]
        for field in required_fields:
            if field not in res:
                LOG.error(f"Missing required field: {field}", agent="coder")
                return PythonFunction(
                    name="error",
                    description=f"Missing required field: {field}",
                    parameters=[],
                    code=""
                )
        
        # Ensure parameters is a list
        if not isinstance(res["parameters"], list):
            LOG.error("Parameters must be a list", agent="coder")
            return PythonFunction(
                name="error",
                description="Parameters must be a list",
                parameters=[],
                code=""
            )
        
        refiner = Refiner(self.model, self.input_name, [])
        refined_res = refiner.run(json.dumps(res), functions)
        return refined_res

class Refiner(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.REFINER, prompts.code_refactor, model, input_name, history)

    def run(self, instruction: str, functions) -> PythonFunction:
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]
        res = super().run(messages, functions)
        LOG.info(res, agent="refiner")
        return PythonFunction(**res)

class Builder_Original(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.BUILDER, prompts.get_actions, model, input_name, history)

    def run(self, instruction: str, functions) -> Build:
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]
        res = super().run(messages, functions)
        LOG.info(res, agent="builder")
        
        # Check if response contains an error
        if "error" in res:
            LOG.error(f"Error in Builder agent: {res['error']}", agent=self.name)
            # Return an empty Build object or raise an exception
            return Build(actions=[], message=f"Error: {res.get('error', 'Unknown error')}")
            
        return Build(**res)

class Builder_bad(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.BUILDER, prompts.get_actions, model, input_name, history)

    def run(self, instruction: str, functions) -> tuple[Build, dict]:
        """
        Runs the builder agent on the given instruction.

        Returns:
            (Build, usage_dict)
            where usage_dict contains prompt_tokens, completion_tokens, total_tokens.
        """
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]

        # Run and capture usage
        res = super().run(messages, functions)
        LOG.info(res, agent="builder")

        # Extract token usage if available
        usage = res.get("usage", {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        })

        # Handle errors gracefully
        if "error" in res:
            LOG.error(f"Error in Builder agent: {res['error']}", agent=self.name)
            return Build(actions=[], message=f"Error: {res.get('error', 'Unknown error')}"), usage

        return Build(**res), usage


class Builder(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.BUILDER, prompts.get_actions, model, input_name, history)

    def run(self, instruction: str, functions) -> tuple[Build, dict]:
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]

        res = super().run(messages, functions)
        LOG.info(res, agent="builder")

        usage = res.get("usage", {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        })

        if "error" in res:
            LOG.error(f"Error in Builder agent: {res['error']}", agent=self.name)
            return Build(actions=[], message=f"Error: {res.get('error', 'Unknown error')}"), usage

        # Append assistant response for conversation history
        self.conversation.messages.append(
            Message(role=RoleType.ASSISTANT, content=res.get("message", ""))
        )

        return Build(**res), usage

    
class Builder_allinone(CoreliAgent):
    def __init__(self, model: str, input_name: str, history: List[Message]):
        super().__init__(AgentType.BUILDER, prompts.big_prompt, model, input_name, history)

    def run(self, instruction: str, functions) -> Union[Build, InvalidInstruction, Clarification]:
        self.conversation.messages.append(
            Message(role=RoleType.USER, content=instruction)
        )
        messages = [
            instr.model_dump(by_alias=True, mode="json")
            for instr in self.conversation.messages
        ]
        res = super().run(messages, functions)
        LOG.info(res, agent="builder")
        
        # Check if response contains an error
        if "error" in res:
            LOG.error(f"Error in Builder_allinone agent: {res['error']}", agent=self.name)
            # Return an empty Build object or raise an exception
            return Build(actions=[], message=f"Error: {res.get('error', 'Unknown error')}")
        
        if res["status"] == "invalid":
            self.conversation.messages.append(
                Message(role=RoleType.ASSISTANT, content=res["error_message"])
            )
            return InvalidInstruction(error_message=res["error_message"])
        if res["status"] == "ambiguous":
            self.conversation.messages.append(
                Message(role=RoleType.ASSISTANT, content=res["clarification"])
            )
            return Clarification(question=res["clarification"])
        acts = []
        for action in res["actions"]:
            txt = (
                    action["tool_name"]
                    + "("
                    + ", ".join(
                        [f"{p['name']}={p['value']}" for p in action["parameters"]]
                    )
                    + ")"
                )
            acts.append(txt)
        self.conversation.messages.append(
            Message(role=RoleType.ASSISTANT, content=res["message"] + "\n" + "\n".join(acts))
        )
        return Build(actions=res["actions"], message=res["message"])
        











