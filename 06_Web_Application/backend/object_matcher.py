
# RASID - Object Matching Engine

IOU_THRESHOLD = 0.50


def calculate_iou(a, b):

    x1 = max(a["x1"], b["x1"])
    y1 = max(a["y1"], b["y1"])

    x2 = min(a["x2"], b["x2"])
    y2 = min(a["y2"], b["y2"])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        max(0, a["x2"] - a["x1"])
        * max(0, a["y2"] - a["y1"])
    )

    area_b = (
        max(0, b["x2"] - b["x1"])
        * max(0, b["y2"] - b["y1"])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def match_objects(rasid_detections, general_detections):

    candidates = []
    matched_rasid = set()
    matched_general = set()

    objects = []

    # Find overlapping bounding boxes.

    for i, rasid in enumerate(rasid_detections):

        for j, general in enumerate(general_detections):

            overlap = calculate_iou(
                rasid["bounding_box"],
                general["bounding_box"],
            )

            if overlap >= IOU_THRESHOLD:

                candidates.append((overlap, i, j))

    candidates.sort(reverse=True)

    # Match each object only once.

    for overlap, i, j in candidates:

        if i in matched_rasid or j in matched_general:
            continue

        matched_rasid.add(i)
        matched_general.add(j)

        rasid = rasid_detections[i]
        general = general_detections[j]

        objects.append({
            "source": "both",
            "rasid": rasid,
            "general": general,
            "bounding_box": rasid["bounding_box"],
            "iou": round(overlap, 4),
        })

    # Keep objects detected only by RASID.

    for i, rasid in enumerate(rasid_detections):

        if i not in matched_rasid:

            objects.append({
                "source": "rasid_only",
                "rasid": rasid,
                "general": None,
                "bounding_box": rasid["bounding_box"],
                "iou": None,
            })

    # Keep objects detected only by COCO.

    for j, general in enumerate(general_detections):

        if j not in matched_general:

            objects.append({
                "source": "general_only",
                "rasid": None,
                "general": general,
                "bounding_box": general["bounding_box"],
                "iou": None,
            })

    for index, obj in enumerate(objects, 1):

        obj["object_id"] = index

    return objects


# Independent tests

if __name__ == "__main__":

    rasid = [{
        "class_name": "airplane",
        "bounding_box": {
            "x1": 10, "y1": 10,
            "x2": 100, "y2": 100,
        },
    }]

    general = [
        {
            "general_class": "airplane",
            "bounding_box": {
                "x1": 12, "y1": 12,
                "x2": 102, "y2": 102,
            },
        },
        {
            "general_class": "chair",
            "bounding_box": {
                "x1": 200, "y1": 200,
                "x2": 300, "y2": 300,
            },
        },
    ]

    result = match_objects(rasid, general)

    assert len(result) == 2
    assert result[0]["source"] == "both"
    assert result[1]["source"] == "general_only"

    print("TEST 1: Duplicate matching PASSED")
    print("TEST 2: Unknown candidate preservation PASSED")

    result = match_objects(rasid, [])

    assert len(result) == 1
    assert result[0]["source"] == "rasid_only"

    print("TEST 3: RASID-only object PASSED")

    result = match_objects([], general)

    assert len(result) == 2

    print("TEST 4: General-only objects PASSED")

    result = match_objects([], [])

    assert len(result) == 0

    print("TEST 5: Empty detections PASSED")

    print("\nALL OBJECT MATCHING TESTS PASSED")
