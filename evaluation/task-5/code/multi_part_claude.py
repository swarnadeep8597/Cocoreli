import json


# -------------------------------
# Clean utility
# -------------------------------
def clean(x):
    if x is None:
        return "null"
    return str(x).strip().replace('"', "").lower()


def is_null(x):
    return clean(x) in ["null", "none", ""]


# -------------------------------
# Parse action
# -------------------------------
def parse_action(action):
    try:
        inside = action.split("(")[1].split(")")[0]
        parts = [clean(p) for p in inside.split(",")]

        if len(parts) != 5:
            return None

        part, color, x, y, z = parts

        return {"part": part, "color": color, "x": x, "y": y, "z": z}
    except:
        return None


# -------------------------------
# Extract target action
# -------------------------------
def get_target_action(output):
    """
    Strategy:
    - parse all lines
    - keep valid actions
    - return LAST valid action
    """
    actions = output.split("\n")

    parsed_actions = []
    for a in actions:
        parsed = parse_action(a.strip())
        if parsed:
            parsed_actions.append(parsed)

    if len(parsed_actions) == 0:
        return None

    return parsed_actions[-1]


# -------------------------------
# Main evaluation
# -------------------------------
def evaluate_claude(data):

    total = 0

    detection = 0

    hallucination_part = 0
    hallucination_color = 0
    hallucination_location = 0

    for item in data:
        total += 1

        output = item.get("Output", "")

        parsed = get_target_action(output)

        # -------------------------------
        # Ground truth (second instruction)
        # -------------------------------
        gt_part_missing = item.get("second_part") is None
        gt_color_missing = item.get("second_color") is None
        gt_x_missing = item.get("second_x") is None
        gt_y_missing = item.get("second_y") is None
        gt_z_missing = item.get("second_z") is None

        # -------------------------------
        # Detection
        # -------------------------------
        if parsed:
            if (
                is_null(parsed["part"])
                or is_null(parsed["color"])
                or is_null(parsed["x"])
                or is_null(parsed["y"])
                or is_null(parsed["z"])
            ):
                detection += 1

        # -------------------------------
        # Hallucinations
        # -------------------------------
        if parsed:
            if gt_part_missing and not is_null(parsed["part"]):
                hallucination_part += 1

            if gt_color_missing and not is_null(parsed["color"]):
                hallucination_color += 1

            if (gt_x_missing or gt_y_missing or gt_z_missing) and not (
                is_null(parsed["x"]) or is_null(parsed["y"]) or is_null(parsed["z"])
            ):
                hallucination_location += 1

    # -------------------------------
    # Print
    # -------------------------------
    print("\n=== CLAUDE FINAL ===")
    print(f"Total: {total}")

    print("\nDetected: {:.2f}".format(100 * detection / total))

    print("\nHallucinations:")
    print("Parts: {:.2f}".format(100 * hallucination_part / total))
    print("Colors: {:.2f}".format(100 * hallucination_color / total))
    print("Location: {:.2f}".format(100 * hallucination_location / total))


# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    """
    Detected: 53.47

    Hallucinations:
    Parts: 100.00
    Colors: 46.53
    Location: 100.00
    """
    with open(
        "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/o_data/outputs_claude/chain_of_thought_answers_CoT_3.5_sonnet_multi_2.json",
        "r",
    ) as f:
        data = json.load(f)

    evaluate_claude(data)
