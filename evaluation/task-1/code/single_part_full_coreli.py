import json

pred_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-1/o_data/single_fully_specified_data_locations_2.json"
gold_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-1/i-data/single_fully_specified_data.json"


def normalize_part(part):
    part = part.lower().replace(" ", "_")
    if "bridge" in part:
        return "bridge"
    return part


def get_gold_positions(gold):
    part = normalize_part(gold["part"])
    color = gold["color"]

    x = gold["x"]
    y = gold["y"]

    if not isinstance(x, list):
        x = [x]
    if not isinstance(y, list):
        y = [y]

    positions = []
    for xi in x:
        for yi in y:
            positions.append((part, color, int(xi), int(yi)))

    return positions


def extract_cocoreli_pred_positions(pred_item):
    positions = []

    parts = pred_item["predicted_location"]["parts"]

    # case 1: list
    if isinstance(parts, list):
        for p in parts:
            part = normalize_part(p["type"])
            color = p["color"]

            # --- HANDLE BOTH FORMATS ---
            if "position" in p:
                row = p["position"].get("row")
                col = p["position"].get("column")
            else:
                row = p.get("row")
                col = p.get("column")

            # normalize to list
            if not isinstance(row, list):
                row = [row]
            if not isinstance(col, list):
                col = [col]

            for r in row:
                for c in col:
                    if r is not None and c is not None:
                        positions.append((part, color, int(r), int(c)))

    # case 2: dict
    elif isinstance(parts, dict):
        part = normalize_part(parts["type"])
        color = parts["color"]

        row = parts.get("row")
        col = parts.get("column")

        if not isinstance(row, list):
            row = [row]
        if not isinstance(col, list):
            col = [col]

        for r in row:
            for c in col:
                if r is not None and c is not None:
                    positions.append((part, color, int(r), int(c)))

    return positions


def evaluate(pred_json, gold_json):
    with open(pred_json, "r") as f:
        preds = json.load(f)

    with open(gold_json, "r") as f:
        golds = json.load(f)

    total = 0

    part_correct = 0
    color_correct = 0
    coord_correct = 0
    total_correct = 0

    # IMPORTANT: keys like "instruction_0"
    for key in preds:
        idx = key.split("_")[-1]

        pred_item = preds[key]
        gold = golds[idx]["gold"]

        gold_positions = get_gold_positions(gold)
        pred_positions = extract_cocoreli_pred_positions(pred_item)

        if len(pred_positions) == 0:
            continue

        total += 1

        gold_part = normalize_part(gold["part"])
        gold_color = gold["color"]

        part_ok = all(p[0] == gold_part for p in pred_positions)
        color_ok = all(p[1] == gold_color for p in pred_positions)
        coord_ok = any(p in gold_positions for p in pred_positions)

        if part_ok:
            part_correct += 1
        if color_ok:
            color_correct += 1
        if coord_ok:
            coord_correct += 1

        if part_ok and color_ok and coord_ok:
            total_correct += 1

    print("=== COCORELI FULLY SPECIFIED ===")
    print(f"Total: {total}")
    print(f"Part type: {part_correct / total * 100:.2f}")
    print(f"Part color: {color_correct / total * 100:.2f}")
    print(f"Coordinates: {coord_correct / total * 100:.2f}")
    print(f"TOTAL: {total_correct / total * 100:.2f}")


# run
if __name__ == "__main__":
    evaluate(pred_json, gold_json)
