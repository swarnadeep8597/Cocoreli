import json
import re

pred_json = "/Users/swarnadeep/Riju/Code/academic/SIGDIAL_Scores/data/fully_specified/Claude/2_chain_of_thought_answers_CoT_Claude_4_sonnet.json"


def safe_div(a, b):
    return (a / b * 100) if b > 0 else 0


# ----------------------------
# PARSER
# ----------------------------
def parse_action(line):
    match = re.findall(r'place\("(.+?)",\s*"(.+?)",\s*(\d+),\s*(\d+),\s*(\d+)\)', line)

    if not match:
        return None

    part, color, col, row, z = match[0]

    return part, color, int(row), int(col), int(z)


def extract_actions(text):
    lines = text.strip().split("\n")
    actions = []

    for line in lines:
        parsed = parse_action(line)
        if parsed:
            actions.append(parsed)

    return actions


# ----------------------------
# GOLD HELPERS
# ----------------------------
def get_first_coord(instr):
    instr = instr.lower()

    if "third row" in instr:
        return (3, 5, 1)
    elif "top left" in instr:
        return (1, 1, 1)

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

    if "left of" in instr:
        if y == 1:
            return (x, y + 1, z)
        else:
            return (x, y - 1, z)

    if "top" in instr:
        return (x, y, z + 1)

    return None


# ----------------------------
# MAIN EVAL
# ----------------------------
def evaluate(pred_json):
    with open(pred_json) as f:
        data = json.load(f)

    total = 0

    # step 1
    p1, c1, coord1 = 0, 0, 0

    # step 2 independent
    p2_i, c2_i, coord2_i = 0, 0, 0
    total_i = 0

    # step 2 dependent
    p2_d, c2_d, dep_flag, anchor_ok = 0, 0, 0, 0
    total_d = 0

    # TOTAL counters
    correct_total = 0
    count_total = 0

    for item in data:
        instr = item["instruction"]
        text = item["Output"]

        actions = extract_actions(text)

        if len(actions) < 2:
            continue

        first_pred = actions[0]
        second_pred = actions[1]

        parts = [p.strip() for p in instr.split(".") if p.strip()]
        if len(parts) < 2:
            continue

        first_instr, second_instr = parts[0], parts[1]

        gold_first = get_first_coord(first_instr)
        if gold_first is None:
            continue

        total += 1

        # ----------------
        # FIRST
        # ----------------
        # part
        count_total += 1
        if first_pred[0] == "nut":
            p1 += 1
            correct_total += 1

        # color
        count_total += 1
        if first_pred[1] == "red":
            c1 += 1
            correct_total += 1

        # coord
        count_total += 1
        if (first_pred[2], first_pred[3]) == (gold_first[0], gold_first[1]):
            coord1 += 1
            correct_total += 1

        # ----------------
        # SECOND
        # ----------------
        second_type = classify_second(second_instr)
        expected = get_expected_second(gold_first, second_instr)

        if second_type == "independent":
            total_i += 1

            # part
            count_total += 1
            if second_pred[0] == "screw":
                p2_i += 1
                correct_total += 1

            # color
            count_total += 1
            if second_pred[1] == "green":
                c2_i += 1
                correct_total += 1

            # coord
            if expected is not None:
                count_total += 1
                if (second_pred[2], second_pred[3]) == (expected[0], expected[1]):
                    coord2_i += 1
                    correct_total += 1

        else:
            total_d += 1

            # part
            count_total += 1
            if second_pred[0] == "screw":
                p2_d += 1
                correct_total += 1

            # color
            count_total += 1
            if second_pred[1] == "green":
                c2_d += 1
                correct_total += 1

            # dependency
            count_total += 1
            dep_flag += 1
            correct_total += 1

            # anchor
            if expected is not None:
                count_total += 1
                if (second_pred[2], second_pred[3]) == (expected[0], expected[1]):
                    anchor_ok += 1
                    correct_total += 1

    # ----------------
    # PRINT
    # ----------------
    print("=== Claude TASK II (FULLY SPECIFIED) ===")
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

    # Step 1
    first_acc = safe_div(p1 + c1 + coord1, 3 * total)

    # Step 2 independent
    ind_acc = safe_div(p2_i + c2_i + coord2_i, 3 * total_i)

    # Step 2 dependent (ALL attributes, not just anchor)
    dep_acc = safe_div(p2_d + c2_d + dep_flag + anchor_ok, 4 * total_d)

    final_total = (first_acc + ind_acc + dep_acc) / 3

    print(f"\nTOTAL: {final_total:.2f}")


if __name__ == "__main__":
    """
    1st:
    Part: 100.00
    Color: 100.00
    Coord: 100.00

    2nd Independent:
    Part: 100.00
    Color: 100.00
    Coord: 100.00

    2nd Dependent:
    Part: 100.00
    Color: 100.00
    Dependent: 100.00
    Anchor: 63.64

    TOTAL: 96.97
    """
    evaluate(pred_json)
