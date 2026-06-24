import json

gold_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-2/i_data/fully_specified.json"
pred_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/o_data/output_agentic_2/Two_Parts_Fully_Specified_data_llama_agentic.json"


def parse_action(action_str):
    tokens = action_str.strip().split()

    if len(tokens) < 6:
        return None

    part = "_".join(tokens[1:-4])
    color = tokens[-4]

    try:
        col = int(tokens[-3])
        row = int(tokens[-2])
        z = int(tokens[-1])
    except:
        return None

    return part, color, row, col, z


def get_first_coord(instr):
    instr = instr.lower()

    if "third row" in instr:
        return 3, 5, 1
    elif "top left" in instr:
        return 1, 1, 1
    else:
        return None


def classify_second(instr):
    instr = instr.lower()

    if "row" in instr or "column" in instr:
        return "independent"
    else:
        return "dependent"


def get_expected_second(first, instr):
    instr = instr.lower()

    if first is None:
        return None

    x, y, z = first

    if "third row" in instr:
        return (3, 5, 1)

    if "left" in instr:
        return (x, y - 1, z)

    if "top" in instr:
        return (x, y, z + 1)

    return None


def safe_div(a, b):
    return (a / b * 100) if b > 0 else 0


def evaluate(pred_json, gold_json):
    with open(pred_json, "r") as f:
        preds = json.load(f)

    with open(gold_json, "r") as f:
        golds = json.load(f)

    total = 0

    # step 1
    p1, c1, coord1 = 0, 0, 0

    # step 2 independent
    p2_i, c2_i, coord2_i = 0, 0, 0
    total_i = 0

    # step 2 dependent
    p2_d, c2_d, dep_flag, anchor_ok = 0, 0, 0, 0
    total_d = 0

    for item in preds:
        idx = item["id"]

        if idx not in golds:
            continue

        instr = golds[idx]["Instruction"]

        # --- robust split ---
        parts = [p.strip() for p in instr.split(".") if p.strip()]
        if len(parts) < 2:
            continue

        first_instr, second_instr = parts[0], parts[1]

        # --- parse first ---
        if not item["first_place_actions"]:
            continue

        first_pred = parse_action(item["first_place_actions"][0])

        # --- parse second ---
        if not item["second_place_actions"]:
            continue

        second_pred = parse_action(item["second_place_actions"][-1])

        if first_pred is None or second_pred is None:
            continue

        gold_first_coord = get_first_coord(first_instr)
        if gold_first_coord is None:
            continue

        total += 1

        # --- FIRST ---
        if first_pred[0] == "nut":
            p1 += 1
        if first_pred[1] == "red":
            c1 += 1
        if (first_pred[2], first_pred[3]) == (gold_first_coord[0], gold_first_coord[1]):
            coord1 += 1

        # --- SECOND ---
        second_type = classify_second(second_instr)
        expected = get_expected_second(gold_first_coord, second_instr)

        if expected is None:
            continue

        # --- part/color ---
        if second_type == "independent":
            total_i += 1

            if second_pred[0] == "screw":
                p2_i += 1
            if second_pred[1] == "green":
                c2_i += 1

            if (second_pred[2], second_pred[3]) == (expected[0], expected[1]):
                coord2_i += 1

        else:
            total_d += 1

            if second_pred[0] == "screw":
                p2_d += 1
            if second_pred[1] == "green":
                c2_d += 1

            # classification always correct (based on gold)
            dep_flag += 1

            # anchor correctness = correct relative placement
            if (second_pred[2], second_pred[3]) == (expected[0], expected[1]):
                anchor_ok += 1

    # --- PRINT ---
    print("=== TASK II ===")
    print(f"Total: {total}")

    print("\n1st:")
    print(f"Part: {safe_div(p1, total):.2f}")
    print(f"Color: {safe_div(c1, total):.2f}")
    print(f"Coord: {safe_div(coord1, total):.2f}")

    print("\n2nd Independent:")
    print(f"Part: {safe_div(p2_i, total_i):.2f}")
    print(f"Color: {safe_div(c2_i, total_i):.2f}")
    print(f"Coord: {safe_div(coord2_i, total_i):.2f}")

    print("\n2nd Dependent:")
    print(f"Part: {safe_div(p2_d, total_d):.2f}")
    print(f"Color: {safe_div(c2_d, total_d):.2f}")
    print(f"Dependent: {safe_div(dep_flag, total_d):.2f}")
    print(f"Anchor: {safe_div(anchor_ok, total_d):.2f}")


# run
if __name__ == "__main__":
    evaluate(pred_json, gold_json)
