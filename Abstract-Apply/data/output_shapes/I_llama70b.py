def generate_i_structure(color: str, start_x: int, start_y: int, start_z: int, height: int):
    """
    Generates a sequence of place actions for an I structure.

    Args:
        color (str): Color of the nuts
        start_x (int): Starting x coordinate of the I structure
        start_y (int): Starting y coordinate of the I structure
        start_z (int): Starting z coordinate of the I structure
        height (int): Height of the I structure

    Returns:
        list: List of place actions for the I structure
    """
    actions = []

    # Vertical column 1
    for y in range(start_y, start_y + height):
        actions.append(f"place(\"{color}\", \"nut\", {y}, {start_x}, {start_z})")
        #actions.append(f"Place a {color} nut at row {y} column {start_x} height {start_z}")

    # Horizontal row
    for x in range(start_x + 1, start_x + height):
        actions.append(f"place(\"{color}\", \"nut\", {start_y + height // 2}, {x}, {start_z})")
        #actions.append(f"Place a {color} nut at row {start_y + height // 2} column {x} height {start_z}")

    # Vertical column 2
    for y in range(start_y, start_y + height):
        actions.append(f"place(\"{color}\", \"nut\", {y}, {start_x + height + 1}, {start_z})")
        #actions.append(f"Place a {color} nut at row {y} column {start_x + height + 1} height {start_z}")

    return actions

if __name__ == "__main__":
    print(generate_i_structure(color="blue", start_x=1, start_y=1, start_z=1, height=10))
