
def inspection_reward(
    action_type,
    correct=None,
    inspections=0,
    min_inspections=3,
    already_inspected=False,
    unavailable=False,
    inspect_cost=0.02
):
    """
    Calculate rewards for signature inspection.

    Genuine label = 1
    Forged label = 0
    """

    # Inspecting a region
    if action_type == "inspect":

        if already_inspected or unavailable:
            return -0.2

        # Small cost for each inspection
        return -inspect_cost

    # Making the final decision
    if action_type == "decision":

        # Prevent decisions without enough inspection
        if inspections < min_inspections:
            return -1.0

        if correct is None:
            raise ValueError("Decision correctness is required.")

        if correct:
            return 1.0

        return -1.0

    raise ValueError("Unknown action type.")
