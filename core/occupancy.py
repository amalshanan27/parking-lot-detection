from shapely.geometry import Polygon, box


def _make_polygon(points):
    poly = Polygon(points)
    if not poly.is_valid:
        poly = poly.buffer(0)   # repairs self-crossing corner order
    return poly


def assign_occupancy(slots, vehicles, min_overlap=0.3):
    """
    slots:    list of {"slot_id": str, "polygon": [[x, y] * 4]}
    vehicles: list of dicts from VehicleDetector.detect()
    Returns one result dict per slot.
    """
    slot_polys = [_make_polygon(s["polygon"]) for s in slots]
    vehicle_boxes = [box(*v["bbox"]) for v in vehicles]

    candidates = []                      # (ratio, slot_index, vehicle_index)
    best_overlap = [0.0] * len(slots)    # strongest overlap seen per slot

    for i, sp in enumerate(slot_polys):
        if sp.area == 0:
            continue
        for j, vb in enumerate(vehicle_boxes):
            ratio = sp.intersection(vb).area / sp.area
            best_overlap[i] = max(best_overlap[i], ratio)
            if ratio >= min_overlap:
                candidates.append((ratio, i, j))

    # strongest overlaps first; each slot and each vehicle used at most once
    candidates.sort(reverse=True)
    matched = {}
    used_vehicles = set()
    for ratio, i, j in candidates:
        if i in matched or j in used_vehicles:
            continue
        matched[i] = (j, ratio)
        used_vehicles.add(j)

    results = []
    for i, slot in enumerate(slots):
        if i in matched:
            j, ratio = matched[i]
            results.append({
                "slot_id": slot["slot_id"],
                "polygon": slot["polygon"],
                "status": "occupied",
                "vehicle_type": vehicles[j]["vehicle_type"],
                "confidence": vehicles[j]["confidence"],
                "overlap": round(ratio, 3),
            })
        else:
            results.append({
                "slot_id": slot["slot_id"],
                "polygon": slot["polygon"],
                "status": "free",
                "vehicle_type": None,
                "confidence": round(1 - best_overlap[i], 3),
                "overlap": round(best_overlap[i], 3),
            })
    return results