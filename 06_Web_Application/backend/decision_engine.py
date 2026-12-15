
# ==========================================
# RASID - Decision Engine
# ==========================================

KNOWN_CLASSES = {
    "airplane",
    "bird",
    "drone",
    "helicopter",
}


def make_decision(
    object_detected,
    rasid_class=None,
    cnn_class=None,
    verifier_status=None,
    general_class=None,
):

    # Case 1: No evidence of an object

    if not object_detected:

        return {
            "status": "no_detection",
            "class_name": None,
            "alert": False,
            "reason": "No object detected",
        }

    # Case 2: Object detected but not recognized

    if rasid_class not in KNOWN_CLASSES:

        return {
            "status": "unknown",
            "class_name": "unknown",
            "alert": True,
            "reason": "Detected object not recognized",
        }

    # Case 3: Conflicting evidence

    if cnn_class != rasid_class:

        return {
            "status": "uncertain",
            "class_name": rasid_class,
            "alert": True,
            "reason": "Classification disagreement",
        }

    if verifier_status != "accepted":

        return {
            "status": "uncertain",
            "class_name": rasid_class,
            "alert": True,
            "reason": "Object verification not confirmed",
        }

    if general_class is not None:

        if general_class not in KNOWN_CLASSES:

            return {
                "status": "uncertain",
                "class_name": rasid_class,
                "alert": True,
                "reason": "General detector disagreement",
            }

        if general_class != rasid_class:

            return {
                "status": "uncertain",
                "class_name": rasid_class,
                "alert": True,
                "reason": "Conflicting detector classes",
            }

    # Case 4: Recognized object

    return {
        "status": "known",
        "class_name": rasid_class,
        "alert": False,
        "reason": "Recognition evidence agrees",
    }


# ==========================================
# Independent Logic Tests
# ==========================================

if __name__ == "__main__":

    tests = [

        (
            "Known airplane",
            make_decision(
                True,
                "airplane",
                "airplane",
                "accepted",
                "airplane",
            ),
            "known",
            False,
        ),

        (
            "Unknown chair",
            make_decision(
                True,
                general_class="chair",
            ),
            "unknown",
            True,
        ),

        (
            "Unknown person",
            make_decision(
                True,
                general_class="person",
            ),
            "unknown",
            True,
        ),

        (
            "Unknown balloon - sensor detected",
            make_decision(True),
            "unknown",
            True,
        ),

        (
            "Conflicting classification",
            make_decision(
                True,
                "helicopter",
                "drone",
                "accepted",
            ),
            "uncertain",
            True,
        ),

        (
            "Rejected verification",
            make_decision(
                True,
                "helicopter",
                "helicopter",
                "rejected",
            ),
            "uncertain",
            True,
        ),

        (
            "No object detected",
            make_decision(False),
            "no_detection",
            False,
        ),
    ]

    print("=" * 50)
    print("RASID DECISION ENGINE TEST")
    print("=" * 50)

    for name, result, status, alert in tests:

        assert result["status"] == status, name
        assert result["alert"] == alert, name

        print(f"\n{name}")
        print("Status:", result["status"])
        print("Alert:", result["alert"])
        print("TEST PASSED")

    print("\nALL DECISION TESTS PASSED")
