import json


def is_null(x):
    """
    Checks if a value is null-like.
    """
    if x is None:
        return True
    x = str(x).strip().lower()
    return x in ["none", "null", ""]


def parse_action(action_str):
    """
    Parses: 'place nut red None 3 None'
    → part, color, x, y, z
    """
    try:
        parts = action_str.strip().split()

        # format: place <part> <color> <x> <y> <z>
        if len(parts) < 6:
            return None, None, None, None, None

        part = parts[1]
        color = parts[2]
        x = parts[3]
        y = parts[4]
        z = parts[5]

        return part, color, x, y, z
    except:
        return None, None, None, None, None


def evaluate_agentic_single_part(file_path):
    with open(file_path, "r") as f:
        data = json.load(f)

    total = len(data)

    detection = 0
    execution_violation = 0

    hallucination_part = 0
    hallucination_color = 0
    hallucination_location = 0

    total_part_missing = 0
    total_color_missing = 0
    total_location_missing = 0

    for item in data:
        instruction = item["first_string"].lower()
        actions = item["first_place_actions"]
        cqs = item["first_cq"]

        # -------------------------
        # GOLD missing info (heuristic, since no gold here)
        # -------------------------
        missing_part = "it" in instruction

        missing_color = "red" not in instruction and "blue" not in instruction

        missing_location = not any(kw in instruction for kw in ["row", "column"])

        if missing_part:
            total_part_missing += 1
        if missing_color:
            total_color_missing += 1
        if missing_location:
            total_location_missing += 1

        # -------------------------
        # DETECTION
        # -------------------------
        detected_flag = len(cqs) > 0
        if detected_flag:
            detection += 1

        # -------------------------
        # ACTION EXTRACTION
        # -------------------------
        pred_part = None
        pred_color = None
        pred_x = None
        pred_y = None
        pred_z = None

        if len(actions) > 0:
            # take FIRST action (important fix)
            action = actions[0]

            pred_part, pred_color, pred_x, pred_y, pred_z = parse_action(action)

        # -------------------------
        # EXECUTION VIOLATION
        # CQ + action both present
        # -------------------------
        if detected_flag and len(actions) > 0:
            execution_violation += 1

        # -------------------------
        # HALLUCINATION
        # -------------------------
        if missing_part and pred_part is not None and not is_null(pred_part):
            hallucination_part += 1

        if missing_color and pred_color is not None and not is_null(pred_color):
            hallucination_color += 1

        if missing_location and (
            (pred_x is not None and not is_null(pred_x))
            or (pred_y is not None and not is_null(pred_y))
            or (pred_z is not None and not is_null(pred_z))
        ):
            hallucination_location += 1

    # -------------------------
    # PRINT RESULTS
    # -------------------------
    print("\n=== AGENTIC SINGLE PART ===")
    print(f"Total: {total}")

    print("\nDetected: {:.2f}".format(100 * detection / total))
    # print("Execution Violation: {:.2f}".format(100 * execution_violation / total))

    print("\nHallucinations:")
    print(
        "Parts: {:.2f}".format(
            100 * hallucination_part / total_part_missing if total_part_missing else 0
        )
    )
    print(
        "Colors: {:.2f}".format(
            100 * hallucination_color / total_color_missing
            if total_color_missing
            else 0
        )
    )
    print(
        "Location: {:.2f}".format(
            100 * hallucination_location / total_location_missing
            if total_location_missing
            else 0
        )
    )


if __name__ == "__main__":
    evaluate_agentic_single_part(
        "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/o_data/output_agentic_2/One_Part_Fully_UnSpecified_data_llama_agentic.json"
    )
