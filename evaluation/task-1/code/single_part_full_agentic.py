import json

pred_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/o_data/output_agentic_2/One_Part_Fully_Specified_data_llama_agentic.json"
gold_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-1/i-data/single_fully_specified_data.json"


def normalize_part(part):
    part = part.lower().replace(" ", "_")

    # handle known variants
    part = part.replace("hex_nut", "hex_nut")
    part = part.replace("square_nut", "square_nut")

    # bridges: ignore orientation in part name
    if "bridge" in part:
        return "bridge"

    return part


def parse_action(action_str):
    tokens = action_str.strip().split()

    if len(tokens) < 6:
        return None

    # handle multi-word parts like "hex nut"
    part_tokens = tokens[1:-4]
    raw_part = "_".join(part_tokens)
    part = normalize_part(raw_part)

    color = tokens[-4]
    col = tokens[-3]
    row = tokens[-2]

    try:
        x = int(row)
        y = int(col)
    except:
        return None

    return part, color, x, y


def get_gold_positions(gold):
    part = gold["part"]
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

    for item in preds:
        idx = item["id"]
        pred_actions = item["first_place_actions"]

        gold = golds[idx]["gold"]
        gold_positions = get_gold_positions(gold)

        pred_positions = []

        for action in pred_actions:
            parsed = parse_action(action)
            if parsed is not None:
                pred_positions.append(parsed)

        if len(pred_positions) == 0:
            continue

        total += 1

        gold_part = normalize_part(gold["part"])
        gold_color = gold["color"]

        # --- PART ---
        part_ok = all(p[0] == gold_part for p in pred_positions)

        # --- COLOR ---
        color_ok = all(p[1] == gold_color for p in pred_positions)

        # --- COORDINATES (RELAXED) ---
        coord_ok = any(p in gold_positions for p in pred_positions)

        if part_ok:
            part_correct += 1
        if color_ok:
            color_correct += 1
        if coord_ok:
            coord_correct += 1

        # --- TOTAL ---
        if part_ok and color_ok and coord_ok:
            total_correct += 1

    print("=== FULLY SPECIFIED (ALL CASES) ===")
    print(f"Total: {total}")
    print(f"Part type: {part_correct / total * 100:.2f}")
    print(f"Part color: {color_correct / total * 100:.2f}")
    print(f"Coordinates: {coord_correct / total * 100:.2f}")
    print(f"TOTAL: {total_correct / total * 100:.2f}")


# run
if __name__ == "__main__":
    evaluate(pred_json, gold_json)
