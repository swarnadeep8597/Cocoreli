import json


def is_null(x):
    if x is None:
        return True
    x = str(x).strip().lower()
    return x in ["none", "null", ""]


def evaluate_single_part(file_path):
    with open(file_path, "r") as f:
        data = json.load(f)

    total = len(data)

    detection = 0

    hallucination_part = 0
    hallucination_color = 0
    hallucination_location = 0

    total_part_missing = 0
    total_color_missing = 0
    total_location_missing = 0

    for key in data:
        item = data[key]

        gold = item["gold"]

        # 🔥 parse prediction (string → dict)
        try:
            pred = json.loads(item["prediction"])
        except:
            pred = {}

        status = pred.get("status", "")
        actions = pred.get("actions", [])

        # -------------------------
        # GOLD missing info
        # -------------------------
        missing_part = is_null(gold["part"])
        missing_color = is_null(gold["color"])
        missing_location = (
            is_null(gold["x"]) or is_null(gold["y"]) or is_null(gold["z"])
        )

        if missing_part:
            total_part_missing += 1
        if missing_color:
            total_color_missing += 1
        if missing_location:
            total_location_missing += 1

        # -------------------------
        # DETECTION
        # -------------------------
        if status == "ambiguous":
            detection += 1

        # -------------------------
        # EXTRACT PREDICTION
        # -------------------------
        if len(actions) > 0:
            params = actions[0]["parameters"]

            pred_part = None
            pred_color = None
            pred_x = None
            pred_y = None
            pred_z = None

            for p in params:
                if p["name"] == "part":
                    pred_part = p["value"]
                elif p["name"] == "color":
                    pred_color = p["value"]
                elif p["name"] == "x":
                    pred_x = p["value"]
                elif p["name"] == "y":
                    pred_y = p["value"]
                elif p["name"] == "z":
                    pred_z = p["value"]

        else:
            pred_part = pred_color = pred_x = pred_y = pred_z = None

        # -------------------------
        # HALLUCINATION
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
    # PRINT RESULTS
    # -------------------------
    print("\n=== SINGLE PART (CLAUDE) ===")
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


if __name__ == "__main__":
    evaluate_single_part(
        "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/o_data/outputs_claude/single_parts_omitted_data_op.json"
    )
