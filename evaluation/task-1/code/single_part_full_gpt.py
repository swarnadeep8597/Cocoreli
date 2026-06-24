import json
import re

pred_json = "/Users/swarnadeep/Riju/Code/academic/SIGDIAL_Scores/data/fully_specified/Gpt/1_chain_of_thought_answers_CoT_Gpt_4_1.json"


def safe_div(a, b):
    return (a / b * 100) if b > 0 else 0


# ----------------------------
# PARSER
# ----------------------------
def parse_action(text):
    matches = re.findall(
        r'place\("(.+?)",\s*"(.+?)",\s*(\d+),\s*(\d+),\s*(\d+)\)', text
    )

    if not matches:
        return None

    actions = []
    for part, color, col, row, z in matches:
        actions.append((part, color, int(row), int(col), int(z)))

    return actions


# ----------------------------
# GOLD HELPERS
# ----------------------------
def extract_part(instr):
    instr = instr.lower()

    if "horizontal bridge" in instr:
        return "h_bridge"
    if "vertical bridge" in instr:
        return "v_bridge"

    tokens = instr.split()
    return tokens[3]  # "Place a red nut..."


def get_gold(instr):
    instr = instr.lower()

    # coordinates
    if "third row" in instr:
        base = (3, 5, 1)
    elif "top left" in instr:
        base = (1, 1, 1)
    else:
        return None

    part = extract_part(instr)

    # color
    if "red" in instr:
        color = "red"
    elif "blue" in instr:
        color = "blue"
    else:
        return None

    return part, color, base


# ----------------------------
# MAIN
# ----------------------------
def evaluate(pred_json):
    with open(pred_json) as f:
        data = json.load(f)

    total = 0
    part_correct = 0
    color_correct = 0
    coord_correct = 0

    for item in data:
        instr = item["instruction"]
        text = item["Output"]

        pred_actions = parse_action(text)
        if pred_actions is None:
            continue

        gold = get_gold(instr)
        if gold is None:
            continue

        gold_part, gold_color, (gx, gy, gz) = gold

        total += 1

        # ----------------
        # PART
        # ----------------
        if all(p[0] == gold_part for p in pred_actions):
            part_correct += 1

        # ----------------
        # COLOR
        # ----------------
        if all(p[1] == gold_color for p in pred_actions):
            color_correct += 1

        # ----------------
        # COORDINATES
        # ----------------
        if "bridge" not in instr:
            # single placement
            if len(pred_actions) == 1:
                if (pred_actions[0][2], pred_actions[0][3]) == (gx, gy):
                    coord_correct += 1

        else:
            coords = [(p[2], p[3]) for p in pred_actions]

            # strict 2-cell bridge assumption
            if "horizontal bridge" in instr:
                expected = [(gx, gy), (gx, gy + 1)]

            elif "vertical bridge" in instr:
                expected = [(gx, gy), (gx + 1, gy)]

            else:
                expected = []

            if len(coords) == len(expected) and set(coords) == set(expected):
                coord_correct += 1

    # ----------------------------
    # PRINT
    # ----------------------------
    print("=== GPT TASK I (FULLY SPECIFIED) ===")
    print(f"Total: {total}")

    print(f"Part: {safe_div(part_correct, total):.2f}")
    print(f"Color: {safe_div(color_correct, total):.2f}")
    print(f"Coordinates: {safe_div(coord_correct, total):.2f}")

    total_acc = safe_div(part_correct + color_correct + coord_correct, 3 * total)
    print(f"TOTAL: {total_acc:.2f}")


if __name__ == "__main__":
    """
    Part: 100.00
    Color: 100.00
    Coordinates: 83.33
    TOTAL: 94.44
    """
    evaluate(pred_json)
