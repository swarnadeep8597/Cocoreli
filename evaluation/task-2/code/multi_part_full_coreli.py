import json

gold_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-2/i_data/fully_specified.json"
pred_json = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-2/o_data/fully_specified_data_locations_2.json"


def safe_div(a, b):
    return (a / b * 100) if b > 0 else 0


def get_first_coord(instr):
    instr = instr.lower()

    if "third row" in instr:
        return 3, 5, 1
    elif "top left" in instr:
        return 1, 1, 1
    return None


def classify_second(instr):
    instr = instr.lower()
    if "row" in instr or "column" in instr:
        return "independent"
    return "dependent"


def get_expected_second(first, instr):
    instr = instr.lower()
    x, y, z = first

    if "third row" in instr:
        return (3, 5, 1)
    if "left" in instr:
        return (x, y - 1, z)
    if "top" in instr:
        return (x, y, z + 1)

    return None


def extract_first(pred_item):
    part = pred_item[0]["1"]["output_location"]["parts"][0]

    return (
        part["type"],
        part["color"],
        part["position"]["row"],
        part["position"]["column"],
        part["position"]["height"],
    )


def extract_second(pred_item):
    second = pred_item[1]["2"]["output_location"]

    if second["direct_placement"]:
        part = second["parts"][0]

        return (
            "independent",
            part["type"],
            part["color"],
            part["position"]["row"],
            part["position"]["column"],
            part["position"]["height"],
        )

    else:
        rel = second["relations"][0]

        target = rel["target_part"]
        anchor = rel["anchor_part"]

        return (
            "dependent",
            target["type"],
            target["color"],
            rel["relation"],
            anchor["type"],
            anchor["color"],
        )


def evaluate(pred_json, gold_json):
    with open(pred_json) as f:
        preds = json.load(f)

    with open(gold_json) as f:
        golds = json.load(f)

    total = 0

    p1, c1, coord1 = 0, 0, 0

    p2_i, c2_i, coord2_i = 0, 0, 0
    total_i = 0

    p2_d, c2_d, dep_flag, anchor_ok = 0, 0, 0, 0
    total_d = 0

    for idx in preds:
        if idx not in golds:
            continue

        pred_item = preds[idx]
        instr = golds[idx]["Instruction"]

        parts = [p.strip() for p in instr.split(".") if p.strip()]
        if len(parts) < 2:
            continue

        first_instr, second_instr = parts[0], parts[1]

        first_pred = extract_first(pred_item)
        second_pred = extract_second(pred_item)

        gold_first = get_first_coord(first_instr)
        if gold_first is None:
            continue

        total += 1

        # --- FIRST ---
        if first_pred[0] == "nut":
            p1 += 1
        if first_pred[1] == "red":
            c1 += 1
        if (first_pred[2], first_pred[3]) == (gold_first[0], gold_first[1]):
            coord1 += 1

        # --- SECOND ---
        expected = get_expected_second(gold_first, second_instr)
        second_type = classify_second(second_instr)

        if second_type == "independent":
            total_i += 1

            _, part, color, row, col, _ = second_pred

            if part == "screw":
                p2_i += 1
            if color == "green":
                c2_i += 1
            if (row, col) == (expected[0], expected[1]):
                coord2_i += 1

        else:
            total_d += 1

            _, part, color, rel, anchor_type, anchor_color = second_pred

            if part == "screw":
                p2_d += 1
            if color == "green":
                c2_d += 1

            if rel in ["left", "on-top"]:
                dep_flag += 1

            if anchor_type == "nut" and anchor_color == "red":
                anchor_ok += 1

    print("=== COCORELI TASK II ===")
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


if __name__ == "__main__":
    evaluate(pred_json, gold_json)
