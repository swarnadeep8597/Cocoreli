import json

pred_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/o_data/multi_turn_2_part_data_locations_2.json"
gold_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/i_data/location_annotations.json"


def is_null(x):
    return x is None or str(x).lower() in ["null", "none", ""]


def evaluate_cocoreli(gold_path, pred_path):

    with open(gold_path) as f:
        gold = json.load(f)

    with open(pred_path) as f:
        pred = json.load(f)

    total = 0

    detection = 0
    hallucination_part = 0
    hallucination_color = 0
    hallucination_location = 0

    for key in gold:
        total += 1

        # -------------------------------
        # GOLD (second instruction)
        # -------------------------------
        g = gold[key]["gold"][1]

        gt_part_missing = g["part"] == "null"
        gt_color_missing = g["color"] == "null"
        gt_x_missing = g["x"] == "null"
        gt_y_missing = g["y"] == "null"
        gt_z_missing = g["z"] == "null"

        # -------------------------------
        # PREDICTION (second step)
        # -------------------------------
        try:
            out = pred[key][1]["2"]["output_location"]
        except:
            out = {}

        part = None
        color = None
        row = None
        col = None
        height = None

        # direct placement
        if "parts" in out:
            p = out["parts"][0]
            part = p.get("type")
            color = p.get("color")

            pos = p.get("position", {})
            row = pos.get("row")
            col = pos.get("column")
            height = pos.get("height")

        # relational placement
        elif "relations" in out:
            rel = out["relations"][0]

            target = rel.get("target_part", {})
            part = target.get("type")
            color = target.get("color")

            # location unresolved explicitly
            row, col, height = None, None, None

        # -------------------------------
        # Detection (ANY null)
        # -------------------------------
        if (
            is_null(part)
            or is_null(color)
            or is_null(row)
            or is_null(col)
            or is_null(height)
        ):
            detection += 1

        # -------------------------------
        # Hallucination (PER EXAMPLE)
        # -------------------------------
        part_h = gt_part_missing and not is_null(part)
        color_h = gt_color_missing and not is_null(color)
        loc_h = (gt_x_missing or gt_y_missing or gt_z_missing) and not (
            is_null(row) or is_null(col) or is_null(height)
        )

        if part_h:
            hallucination_part += 1

        if color_h:
            hallucination_color += 1

        if loc_h:
            hallucination_location += 1

    # -------------------------------
    # FINAL RESULTS
    # -------------------------------
    print("\n=== COCORELI FINAL ===")
    print(f"Total: {total}")

    print("\nDetected: {:.2f}".format(100 * detection / total))

    print("\nHallucinations:")
    print("Parts: {:.2f}".format(100 * hallucination_part / total))
    print("Colors: {:.2f}".format(100 * hallucination_color / total))
    print("Location: {:.2f}".format(100 * hallucination_location / total))


if __name__ == "__main__":
    """
    === COCORELI FINAL ===
    Total: 202

    Detected: 96.53

    Hallucinations:
    Parts: 0.00
    Colors: 0.00
    Location: 0.00
    """
    evaluate_cocoreli(gold_json, pred_json)
