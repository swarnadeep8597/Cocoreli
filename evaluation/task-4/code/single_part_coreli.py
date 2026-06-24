import json

gold_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/i_data/single_fully_specified_unspecified_data.json"
pred_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/o_data/single_fully_specified_unspecified_data_locations_2.json"


def is_null(x):
    if x is None:
        return True
    x = str(x).strip().lower()
    return x in ["null", "none", ""]


def evaluate_cocoreli_single_part(gold_file, pred_file):
    with open(gold_file, "r") as f:
        gold_data = json.load(f)

    with open(pred_file, "r") as f:
        pred_data = json.load(f)

    total = len(pred_data)

    detection = 0

    halluc_part = 0
    halluc_color = 0
    halluc_location = 0

    total_part_missing = 0
    total_color_missing = 0
    total_location_missing = 0

    for key in pred_data:
        gold_id = key.split("_")[1]

        gold = gold_data[gold_id]["gold"]
        pred = pred_data[key]["predicted_location"]

        # -------------------------
        # GOLD missing flags
        # -------------------------
        missing_part = is_null(gold["part"])
        missing_color = is_null(gold["color"])

        missing_x = is_null(gold["x"])
        missing_y = is_null(gold["y"])
        missing_z = is_null(gold["z"])

        missing_location = missing_x or missing_y or missing_z

        if missing_part:
            total_part_missing += 1
        if missing_color:
            total_color_missing += 1
        if missing_location:
            total_location_missing += 1

        # -------------------------
        # EXTRACT PREDICTION
        # -------------------------
        pred_part = None
        pred_color = None
        pred_x = None
        pred_y = None
        pred_z = None

        if isinstance(pred, str):
            pred_part = pred_color = pred_x = pred_y = pred_z = None

        elif "parts" in pred:
            parts = pred["parts"]

            if isinstance(parts, list) and len(parts) > 0:
                p = parts[0]
                pred_part = p.get("type")
                pred_color = p.get("color")

                pos = p.get("position", {})
                pred_x = pos.get("row")
                pred_y = pos.get("column")
                pred_z = pos.get("height")

            elif isinstance(parts, dict):
                pred_part = parts.get("type")
                pred_color = parts.get("color")
                pred_x = parts.get("row")
                pred_y = parts.get("column")
                pred_z = parts.get("height")

        elif "relations" in pred:
            # No direct placement → no hallucination
            pred_part = None
            pred_color = None
            pred_x = None
            pred_y = None
            pred_z = None
        # -------------------------
        # DETECTION (STRICT)
        # -------------------------
        detected_flag = True

        if missing_part and not is_null(pred_part):
            detected_flag = False

        if missing_color and not is_null(pred_color):
            detected_flag = False

        if missing_x and not is_null(pred_x):
            detected_flag = False

        if missing_y and not is_null(pred_y):
            detected_flag = False

        if missing_z and not is_null(pred_z):
            detected_flag = False

        if detected_flag:
            detection += 1

        # -------------------------
        # HALLUCINATION
        # -------------------------
        if missing_part and not is_null(pred_part):
            halluc_part += 1

        if missing_color and not is_null(pred_color):
            halluc_color += 1

        location_hallucinated = False

        if missing_x and not is_null(pred_x):
            location_hallucinated = True

        if missing_y and not is_null(pred_y):
            location_hallucinated = True

        if missing_z and not is_null(pred_z):
            location_hallucinated = True

        if missing_location and location_hallucinated:
            halluc_location += 1

    # -------------------------
    # PRINT RESULTS
    # -------------------------
    print("\n=== COCORELI SINGLE PART ===")
    print(f"Total: {total}")

    print("\nDetected: {:.2f}".format(100 * detection / total))

    print("\nHallucinations:")
    print(
        "Parts: {:.2f}".format(
            100 * halluc_part / total_part_missing if total_part_missing else 0
        )
    )
    print(
        "Colors: {:.2f}".format(
            100 * halluc_color / total_color_missing if total_color_missing else 0
        )
    )
    print(
        "Location: {:.2f}".format(
            100 * halluc_location / total_location_missing
            if total_location_missing
            else 0
        )
    )


if __name__ == "__main__":
    evaluate_cocoreli_single_part(gold_json, pred_json)
