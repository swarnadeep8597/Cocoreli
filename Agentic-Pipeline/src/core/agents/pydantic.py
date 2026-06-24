from typing import List, Union

from pydantic_ai import Agent
from core import prompts
from core.models import AgentType, Build, InvalidInstruction, Clarification, LocatorResponse, DetectionResponse, ValidationResponse, PythonFunction, Structure, Instruction


class CoreliAgent(Agent):
    def __init__(self, type, model, system_prompt, result_type, tools):
        self.type = type
        self.messages = []
        super().__init__(
            model=model,
            system_prompt=system_prompt,
            result_type=result_type,
            tools=tools,
            result_retries=10,
        )


class Designer(CoreliAgent):
    def __init__(self, model, tools):
        super().__init__(
            AgentType.DESIGNER, model, prompts.create_structure, Structure, tools
        )


class Coder(CoreliAgent):
    def __init__(self, model, tools):
        super().__init__(
            AgentType.CODER,
            model,
            prompts.implement_structure,
            PythonFunction,
            tools,
        )


class Refiner(CoreliAgent):
    def __init__(self, model, tools):
        super().__init__(
            AgentType.REFINER, model, prompts.code_refactor, PythonFunction, tools
        )


class Builder(CoreliAgent):
    def __init__(self, model, tools):
        super().__init__(AgentType.BUILDER, model, prompts.get_actions, Build, tools)


class Generator(CoreliAgent):
    def __init__(self, model):
        super().__init__(
            AgentType.GENERATOR, model, prompts.get_conversation, List[Instruction], []
        )


class Validator(CoreliAgent):
    def __init__(self, model, tools):
        super().__init__(
            AgentType.VALIDATOR,
            model,
            prompts.get_validation,
            ValidationResponse,
            tools,
        )


class Locator(CoreliAgent):
    def __init__(self, model, tools):
        super().__init__(
            AgentType.LOCATOR, model, prompts.get_locations, LocatorResponse, tools
        )


class Detector(CoreliAgent):
    def __init__(self, model, tools):
        super().__init__(
            AgentType.DETECTOR, model, prompts.get_designs, DetectionResponse, tools
        )


class Builder_allinone(CoreliAgent):
    def __init__(self, model, tools):
        super().__init__(AgentType.BUILDER, model, prompts.big_prompt, Union[Build, InvalidInstruction, Clarification], tools)