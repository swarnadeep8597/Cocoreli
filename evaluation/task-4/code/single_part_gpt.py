import json


def is_null(x):
    """
    Checks whether a value should be treated as null.
    Handles None, "null", "None", empty strings, etc.
    """
    if x is None:
        return True
    x = str(x).strip().lower()
    return x in ["none", "null", ""]


def evaluate_single_part_gpt(file_path):
    # -------------------------
    # Load data
    # -------------------------
    with open(file_path, "r") as f:
        data = json.load(f)

    total = len(data)

    # -------------------------
    # Counters
    # -------------------------
    detection = 0

    hallucination_part = 0
    hallucination_color = 0
    hallucination_location = 0

    total_part_missing = 0
    total_color_missing = 0
    total_location_missing = 0

    # -------------------------
    # Iterate over dataset
    # -------------------------
    for key in data:
        item = data[key]

        gold = item["gold_prediction"]
        pred = item["predicted_location"]

        # -------------------------
        # GOLD: identify missing fields
        # -------------------------
        missing_part = is_null(gold["part"])
        missing_color = is_null(gold["color"])
        missing_location = (
            is_null(gold["x"]) or is_null(gold["y"]) or is_null(gold["z"])
        )

        # Count how many cases actually have missing info
        if missing_part:
            total_part_missing += 1
        if missing_color:
            total_color_missing += 1
        if missing_location:
            total_location_missing += 1

        # -------------------------
        # Extract prediction safely
        # -------------------------
        pred_part = None
        pred_color = None
        pred_x = None
        pred_y = None
        pred_z = None

        if "parts" in pred:
            parts = pred["parts"]

            # Case 1: list format
            if isinstance(parts, list) and len(parts) > 0:
                part_obj = parts[0]

                pred_part = part_obj.get("type")
                pred_color = part_obj.get("color")

                pos = part_obj.get("position", {})
                pred_x = pos.get("row")
                pred_y = pos.get("column")
                pred_z = pos.get("height")

            # Case 2: dict format
            elif isinstance(parts, dict):
                pred_part = parts.get("type")
                pred_color = parts.get("color")
                pred_x = parts.get("row")
                pred_y = parts.get("column")
                pred_z = parts.get("height")

        elif "relations" in pred:
            # Relations imply model constructed something → hallucination
            pred_part = "RELATION"
            pred_color = "RELATION"
            pred_x = pred_y = pred_z = "RELATION"

        # -------------------------
        # DETECTION (STRICT)
        # Model must respect ALL missing fields
        # -------------------------
        detected_flag = True

        # If any missing field is filled → NOT detected
        if missing_part and pred_part is not None:
            detected_flag = False

        if missing_color and pred_color is not None:
            detected_flag = False

        if missing_location:
            if pred_x is not None or pred_y is not None or pred_z is not None:
                detected_flag = False

        if detected_flag:
            detection += 1

        # -------------------------
        # HALLUCINATION
        # Model fills something that should be null
        # -------------------------
        if missing_part and pred_part is not None:
            hallucination_part += 1

        if missing_color and pred_color is not None:
            hallucination_color += 1

        if missing_location and (
            pred_x is not None or pred_y is not None or pred_z is not None
        ):
            hallucination_location += 1

    # -------------------------
    # Print results
    # -------------------------
    print("\n=== SINGLE PART (GPT) ===")
    print(f"Total: {total}")

    print("\nDetected: {:.2f}".format(100 * detection / total))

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


# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    """
    === SINGLE PART (GPT) ===
    Total: 81

    Detected: 27.16

    Hallucinations:
    Parts: 20.00
    Colors: 2.13
    Location: 100.00
    """
    evaluate_single_part_gpt(
        "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/o_data/single_fully_specified_unspecified_data_locations_2.json"
    )
