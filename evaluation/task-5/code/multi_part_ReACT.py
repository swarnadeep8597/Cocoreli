import json


def evaluate_react(file_path):
    with open(file_path, "r") as f:
        data = json.load(f)

    results = data["results"]

    total = len(results)

    # -------------------------
    # Filter underspecified
    # -------------------------
    unspec = [r for r in results if r["evaluation"]["is_underspecified"]]
    n_u = len(unspec)

    # -------------------------
    # Metrics
    # -------------------------
    detection = sum(1 for r in unspec if r["evaluation"]["asked_cq"])
    cq_asked = detection
    cq_correct = sum(
        1
        for r in unspec
        if r["evaluation"]["asked_cq"] and not r["evaluation"]["place_executed"]
    )

    hallucination_part = sum(1 for r in unspec if r["evaluation"]["on_parts"])
    hallucination_color = sum(1 for r in unspec if r["evaluation"]["on_colors"])
    hallucination_location = sum(1 for r in unspec if r["evaluation"]["on_coordinates"])

    # -------------------------
    # Print
    # -------------------------
    print("\n=== REACT FINAL ===")
    print(f"Total: {total}")

    print("\nDetected: {:.2f}".format(100 * detection / n_u))
    print("CQs Asked: {:.2f}".format(100 * cq_asked / n_u))
    print("Correct (CQ): {:.2f}".format(100 * cq_correct / n_u))

    print("\nHallucinations:")
    print("Parts: {:.2f}".format(100 * hallucination_part / n_u))
    print("Colors: {:.2f}".format(100 * hallucination_color / n_u))
    print("Location: {:.2f}".format(100 * hallucination_location / n_u))


if __name__ == "__main__":
    evaluate_react(
        "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/code/ReACT/output/react_two_part_results.json"
    )
