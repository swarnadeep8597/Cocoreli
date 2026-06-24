from pydantic import BaseModel, Field
from typing import List, Optional, Union
from enum import Enum


class RoleType(str, Enum):
    USER = "user"
    SYSTEM = "system"
    ASSISTANT = "assistant"


class PartType(str, Enum):
    SCREW = "screw"
    NUT = "nut"
    WASHER = "washer"
    HORIZONTAL_BRIDGE = "horizontal bridge"
    VERTICAL_BRIDGE = "vertical bridge"
    BOLT = "bolt"
    GASKET = "gasket"
    HEX_NUT = "hex nut"
    SQUARE_NUT = "square nut"


class PartColor(str, Enum):
    BLUE = "blue"
    ORANGE = "orange"
    RED = "red"
    GREEN = "green"
    YELLOW = "yellow"
    PURPLE = "purple"
    BLACK = "black"
    WHITE = "white"
    BROWN = "brown"
    MAGNETA = "magneta"


class AgentType(str, Enum):
    PLANNER = "planner"
    DESIGNER = "designer"
    CODER = "coder"
    REFINER = "refiner"
    BUILDER = "builder"
    TALKER = "talker"
    VALIDATOR = "validator"
    DETECTOR = "detector"
    MANAGER = "manager"
    LOCATOR = "locator"
    GENERATOR = "generator"


class ParameterType(str, Enum):
    STRING = "string"
    NUMBER = "number"
    OBJECT = "object"


class AtomicActionType(str, Enum):
    PLACE = "place"
    REMOVE = "remove"


class ValidationStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    CLARIFICATION = "clarification"


class ValidInstruction(BaseModel):
    instruction: str = Field(
        ..., description="The valid instruction to be executed by the agent."
    )
    type: Optional[str] = Field(
        "valid", description="The type of the valid instruction."
    )
    # message: str = Field(..., description="The message to be displayed to the user.")

class LocatorResponse(BaseModel):
    instruction: str = Field(
        ..., description="The valid instruction to be executed by the agent."
    )
    
class InvalidInstruction(BaseModel):
    error_message: str = Field(
        ...,
        description="The error message indicating the reason for the invalid instruction.",
    )


class Clarification(BaseModel):
    question: str = Field(
        ...,
        description="The question to be asked to clarify the ambiguous instruction.",
    )


ValidationResponse = Union[ValidInstruction, InvalidInstruction, Clarification]


class StructurePlan(BaseModel):
    plan: str = Field(
        ..., description="The plan for the structure to be executed by the agent."
    )
    name: str = Field(..., description="The name of the structure.")


class DetectionResponse(BaseModel):
    structures: List[StructurePlan] = Field(
        ..., description="The list of detected new structures."
    )


class Parameter(BaseModel):
    name: str = Field(..., description="The name of the parameter.")
    description: str = Field(..., description="The description of the parameter.")
    type: ParameterType = Field(..., description="The type of the parameter.")
    value: Optional[Union[str, int]] = Field(None, description="The value of the parameter.")


class Structure(BaseModel):
    name: str = Field(..., description="The name of the structure.")
    description: str = Field(..., description="The description of the structure.")
    parameters: List[Parameter] = Field(
        ..., description="The list of parameters for the structure."
    )


class PythonFunction(BaseModel):
    name: str = Field(..., description="The name of the function.")
    description: str = Field(..., description="The description of the function.")
    parameters: List[Parameter] = Field(
        ..., description="The list of parameters for the function."
    )
    code: str = Field(..., description="The code of the function.")
    
    def to_dict(self):
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    param.name: {
                        "type": param.type.value,
                        "description": param.description,
                    }
                    for param in self.parameters
                },
                "required": [param.name for param in self.parameters],
                "additionalProperties": False,
            },
        }


class Action(BaseModel):
    tool_name: str = Field(..., description="The name of the tool to be used.")
    parameters: List[Parameter] = Field(
        ..., description="The list of parameters for the tool."
    )
    rationale: str = Field(..., description="The rationale for the action.")


class AtomicAction(BaseModel):
    name: AtomicActionType = Field(..., description="The name of the atomic action.")
    part: PartType = Field(..., description="The type of the part.")
    color: PartColor = Field(..., description="The color of the part.")
    x: int = Field(..., description="The x coordinate of the part.")
    y: int = Field(..., description="The y coordinate of the part.")
    z: int = Field(..., description="The z coordinate of the part.")


class Message(BaseModel):
    role: RoleType = Field(
        ..., description="The role of the agent in the conversation."
    )
    content: str = Field(..., description="The content of the instruction.")


class Conversation(BaseModel):
    messages: List[Message]


class Instruction(BaseModel):
    step: int = Field(..., description="The step number of the instruction.")
    text: str = Field(..., description="The text of the instruction.")
    new_structure: bool = Field(
        ..., description="Whether the instruction introduces a new structure."
    )
    actions: List[AtomicAction] = Field(
        ..., description="The list of actions to be executed by the agent."
    )
    validation_status: ValidationStatus = Field(
        ..., description="The validation status of the instruction."
    )
    validation_error: str = Field(
        ...,
        description="The error message indicating the reason for the invalid instruction.",
    )


class Build(BaseModel):
    actions: List[Action] = Field(
        ..., description="The list of actions to be executed by the agent."
    )
    message: str = Field(..., description="The message to be displayed to the user after executing all actions.")

