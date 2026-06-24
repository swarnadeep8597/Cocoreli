from models import A, P, PartColor, PartType

def place(part: PartType, color: PartColor, x: int, y: int, z: int):
    """Place a part on the grid.
    
    Args:
        part: The part to place on the grid.
        color: The color of the part.
        x: The x-coordinate of the part on the grid.
        y: The y-coordinate of the part on the grid.
        z: The z-coordinate of the part on the grid.
    """  
    return [A(name="place", parameters=[P(name="part", value=part), P(name="color", value=color), P(name="x", value=x), P(name="y", value=y), P(name="z", value=z)])]
    
def remove(part: PartType, color: PartColor, x: int, y: int, z: int):
    """Remove a part from the grid.
    
    Args:
        part: The part to remove from the grid.
        color: The color of the part.
        x: The x-coordinate of the part on the grid.
        y: The y-coordinate of the part on the grid.
        z: The z-coordinate of the part on the grid.
    """
    return [A(name="remove", parameters=[P(name="part", value=part), P(name="color", value=color), P(name="x", value=x), P(name="y", value=y), P(name="z", value=z)])]

def build_concept_1(part: PartType, color: PartColor, x: int, y: int, z: int, height: int):
    """Build a concept 1 part on the grid.
    
    Args:
        part: The part type that concept_1 is made of.
        color: The color of concept_1.
        x: The x-coordinate of the base part of concept_1 on the grid.
        y: The y-coordinate of the base part of concept_1 on the grid.
        z: The z-coordinate of the base part of concept_1 on the grid.
        height: The height of concept_1.
    """
    actions = []
    for i in range(height):
        actions.extend(place(part, color, x, y, z + i))
    return actions
    
def build_tower(part: PartType, color: PartColor, x: int, y: int, z: int, height: int):
    """Build a tower structure on the grid.
    
    Args:
        part: The part type that concept_1 is made of.
        color: The color of concept_1.
        x: The x-coordinate of the base part of concept_1 on the grid.
        y: The y-coordinate of the base part of concept_1 on the grid.
        z: The z-coordinate of the base part of concept_1 on the grid.
        height: The height of concept_1.
    """
    actions = []
    for i in range(height):
        actions.extend(place(part, color, x, y, z + i))
    return actions
