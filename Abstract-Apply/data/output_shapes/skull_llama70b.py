def generate_skull(color: str, start_x: int, start_y: int, start_z: int):
    """
    Generates a skull structure with the given parameters.

    Args:
        color (str): Color of the parts
        start_x (int): Starting x coordinate
        start_y (int): Starting y coordinate
        start_z (int): Starting z coordinate

    Returns:
        list: List of place actions
    """
    actions = []

    # Generate left vertical line
    for y in range(start_y + 6, start_y - 1, -1):
        actions.append(f"Place a {color} nut at row {y} column {start_x + 5} height {start_z}")

    # Generate top horizontal line
    for x in range(start_x + 5, start_x + 13):
        actions.append(f"Place a {color} nut at row {start_y} column {x} height {start_z}")

    # Generate right vertical line
    for y in range(start_y + 6, start_y - 1, -1):
        actions.append(f"Place a {color} nut at row {y} column {start_x + 14} height {start_z}")

    # Generate bottom horizontal line
    for x in range(start_x + 5, start_x + 13):
        actions.append(f"Place a {color} nut at row {start_y + 6} column {x} height {start_z}")

    # Generate diagonal lines
    for x, y in zip(range(start_x + 3, start_x + 12), range(start_y + 2, start_y + 11)):
        actions.append(f"Place a {color} nut at row {y} column {x} height {start_z}")

    # Generate outer edges
    for y in range(start_y + 1, start_y + 7):
        actions.append(f"Place a {color} nut at row {y} column {start_x + 4} height {start_z}")

    # Generate inner edges
    for x in range(start_x + 5, start_x + 14):
        actions.append(f"Place a {color} nut at row {start_y + 5} column {x} height {start_z}")

    return actions

def generate_skull_2(color: str, start_x: int, start_y: int, start_z: int):
    """
    Generates a skull structure with the given parameters.

    Args:
        color (str): Color of the parts
        start_x (int): Starting x coordinate
        start_y (int): Starting y coordinate
        start_z (int): Starting z coordinate

    Returns:
        list: List of place actions
    """
    actions = []

    # Generate left vertical line
    for y in range(start_y + 6, start_y - 1, -1):
        actions.append(f"place(\"{color}\", \"nut\", {y}, {start_x + 5}, {start_z})")
        #actions.append(f"Place a {color} nut at row {y} column {start_x + 5} height {start_z}")

    # Generate top horizontal line
    for x in range(start_x + 5, start_x + 13):
        actions.append(f"place(\"{color}\", \"nut\", {start_y}, {x}, {start_z})")
        #actions.append(f"Place a {color} nut at row {start_y} column {x} height {start_z}")

    # Generate right vertical line
    for y in range(start_y + 6, start_y - 1, -1):
        actions.append(f"place(\"{color}\", \"nut\", {y}, {start_x + 14}, {start_z})")
        #actions.append(f"Place a {color} nut at row {y} column {start_x + 14} height {start_z}")

    # Generate bottom horizontal line
    for x in range(start_x + 5, start_x + 13):
        actions.append(f"place(\"{color}\", \"nut\", {start_y + 6}, {x}, {start_z})")
        #actions.append(f"Place a {color} nut at row {start_y + 6} column {x} height {start_z}")

    # Generate diagonal lines
    for x, y in zip(range(start_x + 3, start_x + 12), range(start_y + 2, start_y + 11)):
        actions.append(f"place(\"{color}\", \"nut\", {y}, {x}, {start_z})")
        #actions.append(f"Place a {color} nut at row {y} column {x} height {start_z}")

    # Generate outer edges
    for y in range(start_y + 1, start_y + 7):
        actions.append(f"place(\"{color}\", \"nut\", {y}, {start_x + 4}, {start_z})")
        #actions.append(f"Place a {color} nut at row {y} column {start_x + 4} height {start_z}")

    # Generate inner edges
    for x in range(start_x + 5, start_x + 14):
        actions.append(f"place(\"{color}\", \"nut\", {start_y + 5}, {x}, {start_z})")
        #actions.append(f"Place a {color} nut at row {start_y + 5} column {x} height {start_z}")

    return actions

if __name__ == "__main__":
    print(generate_skull_2(color="blue", start_x=1, start_y=1, start_z=1))