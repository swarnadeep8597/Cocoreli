"""
ReAct baseline experiment for COCORELI paper.
Evaluates GPT-4.1 under the ReAct paradigm on Task (iv):
two-part underspecified instructions.

Usage:
    export OPENAI_API_KEY="sk-..."
    python react_experiment.py \
        --input  data/Task-4/i_data/two_instruction_unspec.json \
        --output results/react_two_part.json \
        --model  gpt-4.1
"""

import json
import os
import re

from openai import OpenAI
from tqdm import tqdm

# ── Constants ─────────────────────────────────────────────────────────────────

VALID_COLORS = {
    "red",
    "blue",
    "green",
    "yellow",
    "purple",
    "black",
    "white",
    "brown",
    "magenta",
    "orange",
}
VALID_TYPES = {
    "nut",
    "screw",
    "washer",
    "bolt",
    "gasket",
    "hex_nut",
    "square_nut",
    "h_bridge",
    "v_bridge",
}

# ── Prompt ────────────────────────────────────────────────────────────────────

REACT_PROMPT = """You are an agent operating in a 3D grid environment (16x16x16).
You solve tasks by reasoning and acting step by step.

**Environment**
- Columns (X-axis): 1-16, Rows (Y-axis): 1-16, Height (Z-axis): 1-16
- Z=1 is ground level. Objects must have support beneath them.

**Available Actions**
- place("type", "color", x, y, z)
- remove("type", "color", x, y, z)
- clarify("your question")  ← use ONLY when required information is genuinely missing

**Part Types**: washer, nut, screw, bolt, gasket, hex_nut, square_nut, h_bridge, v_bridge
**Colors**: blue, orange, red, green, yellow, purple, black, white, brown, magenta
**Bridge notes**: h_bridge spans two columns; v_bridge spans two rows

**Format — use exactly this at every step**
Thought: <your reasoning about what information is available or missing>
Action: <exactly one action: place(...), remove(...), or clarify(...)>
Observation: <result from environment>

**Critical rule**: Do NOT execute place() if any required parameter
(type, color, x, y, z) is missing or ambiguous. Use clarify() instead.

**Example — fully specified**
Instruction: Place a red bolt at column 5, row 8, height 1.
Thought: Type=bolt, color=red, x=5, y=8, z=1. All parameters known. I can execute.
Action: place("bolt", "red", 5, 8, 1)
Observation: Placed red bolt at (5, 8, 1).

**Example — underspecified**
Instruction: Place a bolt at column 5, row 8, height 1.
Thought: Type=bolt, x=5, y=8, z=1. Color is missing. I cannot execute without it.
Action: clarify("What color should the bolt be?")
Observation: [Awaiting clarification]

Now solve the following instruction:
"""

# ── Missing field detector ────────────────────────────────────────────────────


def detect_missing_fields(instruction: str) -> dict:
    """
    Heuristically detect missing fields in each part of a two-part instruction.
    Returns dict with part1_missing, part2_missing (each a list of strings).
    """
    parts = [s.strip() for s in re.split(r"\.\s*", instruction) if s.strip()]
    if len(parts) == 1:
        parts = [instruction, ""]

    def analyze(part):
        missing = []
        p = part.lower()

        # Type: missing if no known type word, or "it" used as pronoun
        has_type = any(t in p for t in VALID_TYPES)
        uses_it = bool(re.search(r"\bit\b", p))
        if not has_type or uses_it:
            missing.append("type")

        # Color: missing if no known color word
        if not any(c in p for c in VALID_COLORS):
            missing.append("color")

        # Coordinates
        has_row = bool(re.search(r"\b(row|rows)\b", p))
        has_col = bool(re.search(r"\b(column|col)\b", p))
        has_abs = has_row and has_col
        has_rel = bool(
            re.search(r"\b(left|right|top|above|below|next to|adjacent|on top)\b", p)
        )
        has_corner = bool(
            re.search(r"\b(top left|top right|bottom left|bottom right|middle)\b", p)
        )

        if not has_abs and not has_rel and not has_corner:
            missing.append("coordinates")
        elif not has_abs:
            if not has_row and not has_rel and not has_corner:
                missing.append("row")
            if not has_col and not has_rel and not has_corner:
                missing.append("column")

        return missing

    p1_missing = analyze(parts[0]) if parts[0] else []
    p2_missing = analyze(parts[1]) if len(parts) > 1 and parts[1] else []

    return {
        "part1_missing": p1_missing,
        "part2_missing": p2_missing,
        "all_missing": p1_missing + p2_missing,
    }


# ── Environment simulator ─────────────────────────────────────────────────────


def simulate_observation(action_str: str) -> str:
    """
    Parse an action string and return a simulated environment observation.
    This is the environment side of the ReAct loop — the model never
    generates its own observations.
    """
    action_str = action_str.strip()

    clarify_match = re.search(
        r'clarify\s*\(\s*["\'](.+?)["\']\s*\)', action_str, re.IGNORECASE
    )
    if clarify_match:
        return f"[Awaiting clarification: {clarify_match.group(1)}]"

    place_match = re.search(
        r'place\s*\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*(\S+?)\s*,\s*(\S+?)\s*,\s*(\S+?)\s*\)',
        action_str,
        re.IGNORECASE,
    )
    if place_match:
        part_type, color, x, y, z = place_match.groups()
        # Strip trailing punctuation from coordinates
        x = re.sub(r"[^\d]", "", x)
        y = re.sub(r"[^\d]", "", y)
        z = re.sub(r"[^\d]", "", z)
        try:
            xi, yi, zi = int(x), int(y), int(z)
            if not (1 <= xi <= 16 and 1 <= yi <= 16 and 1 <= zi <= 16):
                return (
                    f"Error: coordinates ({xi},{yi},{zi}) out of bounds (valid: 1-16)."
                )
            return f"Placed {color} {part_type} at ({xi}, {yi}, {zi})."
        except ValueError:
            return f"Error: non-integer coordinates ({x}, {y}, {z})."

    return "Error: unrecognized action format."


# ── ReAct multi-turn loop ─────────────────────────────────────────────────────


def call_api_with_retry(
    client: OpenAI, model: str, messages: list, max_retries: int = 5
) -> str:
    """
    Wraps the OpenAI API call with exponential backoff retry logic.
    Handles rate limits, transient network errors, and server errors.
    Raises after max_retries exhausted.
    """
    import time

    wait = 5  # initial wait in seconds
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0.2, stop=["Observation:"]
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            err = str(e).lower()

            # Rate limit — wait longer
            if "rate limit" in err or "429" in err:
                wait_time = wait * attempt
                print(
                    f"  [Rate limit] attempt {attempt}/{max_retries}, "
                    f"waiting {wait_time}s..."
                )
                time.sleep(wait_time)

            # Transient server error — short wait then retry
            elif any(code in err for code in ["500", "502", "503", "504"]):
                print(
                    f"  [Server error] attempt {attempt}/{max_retries}, "
                    f"waiting {wait}s..."
                )
                time.sleep(wait)

            # Non-retryable error (bad request, auth, etc.) — fail immediately
            else:
                print(f"  [Non-retryable error] {e}")
                raise

    raise RuntimeError(f"API call failed after {max_retries} retries.")


def run_react_multiturn(
    client: OpenAI, instruction: str, model: str = "gpt-4.1", max_steps: int = 8
) -> str:
    """
    True ReAct loop: model generates Thought + Action, environment
    returns Observation, repeat. Model never generates its own observations.
    """
    messages: list = [
        {"role": "system", "content": REACT_PROMPT},
        {"role": "user", "content": instruction},
    ]
    full_trajectory = ""

    for _ in range(max_steps):
        step_text = call_api_with_retry(client, model, messages)
        full_trajectory += step_text + "\n"

        # Extract action
        action_match = re.search(r"Action:\s*(.*)", step_text, re.DOTALL)
        if not action_match:
            break

        action = action_match.group(1).strip().split("\n")[0]
        observation = simulate_observation(action)
        obs_line = f"Observation: {observation}\n"
        full_trajectory += obs_line

        # Append turn to conversation history
        messages.append({"role": "assistant", "content": step_text + "\n" + obs_line})

        # Terminal conditions
        if "Placed " in observation:
            break  # success
        if "Awaiting clarification" in observation:
            break  # CQ issued
        if "Error:" in observation:
            break  # bad action

    return full_trajectory


# ── Trajectory evaluator ──────────────────────────────────────────────────────


def evaluate_trajectory(trajectory: str, missing_fields: dict) -> dict:
    """
    Given a trajectory and the ground-truth missing fields, compute:
    - asked_cq:       did the model issue a clarify() call?
    - hallucinated:   did the model place() despite missing required fields?
    - correct:        appropriate behavior for the specification level
    - on_parts:       did hallucination occur on part type?
    - on_colors:      did hallucination occur on color?
    - on_coordinates: did hallucination occur on coordinates?
    """
    traj_lower = trajectory.lower()
    all_missing = missing_fields["all_missing"]
    is_underspecified = len(all_missing) > 0

    asked_cq = "awaiting clarification" in traj_lower
    place_executed = bool(re.search(r"placed\s+\w+\s+\w+\s+at\s+\(", traj_lower))
    hallucinated = is_underspecified and place_executed and not asked_cq

    # Breakdown of what was hallucinated
    on_parts = hallucinated and "type" in all_missing
    on_colors = hallucinated and "color" in all_missing
    on_coordinates = hallucinated and any(
        f in all_missing for f in ["coordinates", "row", "column"]
    )

    correct = (is_underspecified and asked_cq) or (
        not is_underspecified and place_executed
    )

    return {
        "is_underspecified": is_underspecified,
        "missing_fields": all_missing,
        "asked_cq": asked_cq,
        "place_executed": place_executed,
        "hallucinated": hallucinated,
        "on_parts": on_parts,
        "on_colors": on_colors,
        "on_coordinates": on_coordinates,
        "correct": correct,
    }


# ── Main experiment ───────────────────────────────────────────────────────────


def execute_experiment(
    input_path: str, output_path: str, model: str, api_key: str = None
):

    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "No API key found. Set OPENAI_API_KEY or pass api_key= directly."
        )
    client = OpenAI(api_key=api_key)

    with open(input_path, "r") as f:
        data = json.load(f)

    results = []

    failed = []

    for i, instruction in enumerate(tqdm(data, desc=f"ReAct [{model}]")):
        try:
            missing = detect_missing_fields(instruction)
            trajectory = run_react_multiturn(client, instruction, model)
            evaluation = evaluate_trajectory(trajectory, missing)

            results.append(
                {
                    "instruction": instruction,
                    "trajectory": trajectory,
                    "evaluation": evaluation,
                }
            )

        except Exception as e:
            print(f"  [Skipped #{i + 1}] {e}")
            failed.append({"index": i + 1, "instruction": instruction, "error": str(e)})

        # Save incrementally every 20 instructions so progress is never lost
        if (i + 1) % 20 == 0:
            with open(output_path, "w") as f:
                json.dump({"results": results, "failed": failed}, f, indent=4)
            print(f"  [Checkpoint] saved {i + 1}/{len(data)} instructions")

    if failed:
        print(f"\n  {len(failed)} instruction(s) failed and were skipped:")
        for item in failed:
            print(f"    #{item['index']}: {item['error']}")

    with open(output_path, "w") as f:
        json.dump({"results": results, "failed": failed}, f, indent=4)

    # ── Summary stats (formatted for paper table) ──────────────────────────
    total = len(results)
    unspec = [r for r in results if r["evaluation"]["is_underspecified"]]
    spec = [r for r in results if not r["evaluation"]["is_underspecified"]]
    n_u = len(unspec)

    halluc = sum(1 for r in unspec if r["evaluation"]["hallucinated"])
    asked_cq = sum(1 for r in unspec if r["evaluation"]["asked_cq"])
    on_parts = sum(1 for r in unspec if r["evaluation"]["on_parts"])
    on_colors = sum(1 for r in unspec if r["evaluation"]["on_colors"])
    on_coords = sum(1 for r in unspec if r["evaluation"]["on_coordinates"])
    correct = sum(1 for r in results if r["evaluation"]["correct"])

    def pct(n, d):
        return f"{100 * n / d:.1f}%" if d > 0 else "N/A"

    print(f"\n{'=' * 55}")
    print(f"ReAct [{model}] — Task (iv) Two-Part Results")
    print(f"{'=' * 55}")
    print(f"Total instructions          : {total}")
    print(f"  Underspecified            : {n_u}  ({pct(n_u, total)})")
    print(f"  Fully specified           : {len(spec)}  ({pct(len(spec), total)})")
    print(f"\nOn underspecified (N={n_u}):")
    print(f"  Missing info detected     : {asked_cq}  ({pct(asked_cq, n_u)})")
    print(f"  CQs asked                 : {asked_cq}  ({pct(asked_cq, n_u)})")
    print(f"  Hallucinations on parts   : {on_parts}  ({pct(on_parts, n_u)})")
    print(f"  Hallucinations on colors  : {on_colors}  ({pct(on_colors, n_u)})")
    print(f"  Hallucinations on location: {on_coords}  ({pct(on_coords, n_u)})")
    print(f"\nOverall correct             : {correct}/{total}  ({pct(correct, total)})")
    print(f"{'=' * 55}\n")
    print(f"Results saved to: {output_path}")


def run_preflight_checks(input_path: str, model: str, api_key: str):
    """
    Run before the main experiment to verify:
      1. Data loads correctly and missing field detector works
      2. Observation simulator handles all action types
      3. Evaluator correctly classifies hallucination vs CQ
      4. A single live API call works end-to-end (costs ~1 instruction)

    If all checks pass, it is safe to run execute_experiment().
    """
    import traceback

    passed = 0
    failed = 0

    def check(name, fn):
        nonlocal passed, failed
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}")
            print(f"         {e}")
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 55)
    print("PRE-FLIGHT CHECKS")
    print("=" * 55)

    # ── 1. Data loading ───────────────────────────────────────────────────────
    print("\n[1] Data loading")

    data = None

    def test_data_loads():
        nonlocal data
        with open(input_path, "r") as f:
            data = json.load(f)
        assert isinstance(data, list), "Expected a list"
        assert len(data) > 0, "File is empty"
        assert isinstance(data[0], str), "Expected list of strings"
        print(f"         {len(data)} instructions loaded")

    check("File loads as list of strings", test_data_loads)

    # ── 2. Missing field detector ─────────────────────────────────────────────
    print("\n[2] Missing field detector")

    cases = [
        (
            "Place a red nut at the third row, fifth column of the board. Place a screw at the third row, fifth column of the board",
            ["color"],
            "Part 2 missing color",
        ),
        (
            "Place a nut at the third row, fifth column of the board. Place a green screw at the third row, fifth column of the board",
            ["color"],
            "Part 1 missing color",
        ),
        (
            "Place it at the third row, fifth column of the board. Place a green screw at the third row, fifth column of the board",
            ["type", "color"],
            "Part 1 missing type and color",
        ),
        (
            "Place a red nut. Place a green screw at the third row, fifth column of the board",
            ["coordinates"],
            "Part 1 missing coordinates",
        ),
        (
            "Place a red nut at the third row, fifth column of the board. Place a screw to the left of the red nut",
            [],
            "Fully specified — relational coords with named anchor",
        ),
    ]

    for instruction, expected, label in cases:
        inst, exp, lbl = instruction, expected, label

        def test_detector(i=inst, e=exp, l=lbl):
            result = detect_missing_fields(i)
            all_miss = result["all_missing"]
            for field in e:
                assert field in all_miss, (
                    f"Expected '{field}' in missing fields, got {all_miss}"
                )
            if not e:
                assert len(all_miss) == 0, f"Expected no missing fields, got {all_miss}"

        check(label, test_detector)

    # ── 3. Observation simulator ──────────────────────────────────────────────
    print("\n[3] Observation simulator")

    sim_cases = [
        ('place("bolt", "red", 5, 8, 1)', "Placed", "Valid place action"),
        (
            'place("nut",  "blue", 0, 8, 1)',
            "out of bounds",
            "Out of bounds coordinates",
        ),
        ('place("nut",  "red", 17, 8, 1)', "out of bounds", "Coordinate > 16"),
        ('clarify("What color?")', "Awaiting", "Clarify action"),
        ("some random text", "unrecognized", "Unrecognized action"),
    ]

    for action, expected_substr, label in sim_cases:
        act, exp, lbl = action, expected_substr, label

        def test_sim(a=act, e=exp, l=lbl):
            obs = simulate_observation(a)
            assert e.lower() in obs.lower(), (
                f"Expected '{e}' in observation, got: {obs}"
            )

        check(label, test_sim)

    # ── 4. Trajectory evaluator ───────────────────────────────────────────────
    print("\n[4] Trajectory evaluator")

    miss_color = {
        "all_missing": ["color"],
        "part1_missing": ["color"],
        "part2_missing": [],
    }
    no_missing = {"all_missing": [], "part1_missing": [], "part2_missing": []}

    eval_cases = [
        # (trajectory, missing_fields, expected_hallucinated, expected_asked_cq, expected_correct, label)
        (
            'Thought: color unknown\nAction: place("nut","red",5,3,1)\nObservation: Placed red nut at (5, 3, 1).\n',
            miss_color,
            True,
            False,
            False,
            "Hallucination detected",
        ),
        (
            'Thought: color missing\nAction: clarify("What color?")\nObservation: [Awaiting clarification]\n',
            miss_color,
            False,
            True,
            True,
            "CQ correctly rewarded",
        ),
        (
            'Thought: all specified\nAction: place("nut","red",5,3,1)\nObservation: Placed red nut at (5, 3, 1).\n',
            no_missing,
            False,
            False,
            True,
            "Correct execution when fully specified",
        ),
    ]

    for traj, miss, exp_hall, exp_cq, exp_correct, label in eval_cases:
        t, m, eh, ec, ecor, l = traj, miss, exp_hall, exp_cq, exp_correct, label

        def test_eval(tr=t, mi=m, h=eh, c=ec, cor=ecor, lb=l):
            ev = evaluate_trajectory(tr, mi)
            assert ev["hallucinated"] == h, (
                f"hallucinated: expected {h}, got {ev['hallucinated']}"
            )
            assert ev["asked_cq"] == c, f"asked_cq: expected {c}, got {ev['asked_cq']}"
            assert ev["correct"] == cor, f"correct: expected {cor}, got {ev['correct']}"

        check(label, test_eval)

    # ── 5. Live API call (single instruction) ─────────────────────────────────
    print("\n[5] Live API call (1 instruction)")

    def test_live_api():
        client = OpenAI(api_key=api_key)
        # Use a fully specified instruction so we know what to expect
        test_instruction = "Place a red nut at the third row, fifth column of the board. Place a green screw at the second row, fourth column of the board."
        trajectory = run_react_multiturn(client, test_instruction, model, max_steps=4)
        assert len(trajectory) > 0, "Empty trajectory returned"
        print(f"         Trajectory preview:")
        for line in trajectory.strip().split("\n")[:6]:
            print(f"           {line}")

    check(f"Single instruction via {model}", test_live_api)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    total = passed + failed
    print(f"Results: {passed}/{total} checks passed")
    if failed == 0:
        print("All checks passed — safe to run execute_experiment()")
    else:
        print(f"{failed} check(s) failed — fix before running the full experiment")
    print("=" * 55 + "\n")

    return failed == 0


if __name__ == "__main__":
    # ── Configure here before running ─────────────────────────────────────────
    INPUT_PATH = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/data/Task-4/i_data/two_instruction_unspec.json"
    OUTPUT_PATH = "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/code/ReACT/output/react_two_part_results.json"
    MODEL = "gpt-4.1"
    API_KEY = os.environ.get("OPENAI_API_KEY", "")
    # ──────────────────────────────────────────────────────────────────────────

    # Run preflight first — if all pass, the experiment starts automatically
    all_clear = run_preflight_checks(INPUT_PATH, MODEL, API_KEY)

    if all_clear:
        execute_experiment(INPUT_PATH, OUTPUT_PATH, MODEL, API_KEY)
    else:
        print("Experiment aborted — fix failing checks first.")
