"""Conservative post-release evidence from one fresh, calibrated RGB-D view."""
import numpy as np

from embodive.effects.vision import _sample


def _unknown(reason):
    return dict(state="unknown", reason=reason)


def _unique(parts):
    # Several detectors can report the same physical rim.
    if not parts:
        return None
    best = min(parts, key=lambda p: p["score"])
    if all(np.linalg.norm(np.subtract(p["xy"], best["xy"])) < .018 for p in parts):
        return best


def _visible(frame, table, obj, radius, ceiling):
    grid = np.linspace(-radius, radius, 25)
    points = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2) + obj["xy"]
    sample = _sample(frame, table, points, float(obj["height"]))
    if sample is None:
        return False
    levels, _ = sample
    return bool(levels.max() < ceiling and levels.min() > -.01 and
                np.count_nonzero(abs(levels-obj["height"]) < .009) >= 6)


def check_delivery(frame, table, source, destination, relation, release_xy, wrist):
    """A separated footprint is actionable. Consistency only describes geometry."""
    from embodive.perception.vision import LABELS, detect
    name, target = source["name"], destination["name"]
    package = name in LABELS and (relation, target) == ("IN", "basket")
    if not package and (name, relation, target) != ("bowl", "ON", "plate"):
        return _unknown("unsupported_pair")
    if frame is None or wrist is None or release_xy is None:
        return _unknown("missing_view")
    if not np.isfinite(np.r_[table, wrist[:2], release_xy, destination["xy"]]).all():
        return _unknown("invalid_pose")
    if np.linalg.norm(np.subtract(release_xy, destination["xy"])) > .055:
        return _unknown("offset_outside_target")
    parts = detect(frame, table)
    support = _unique([p for p in parts if p["name"] == target])
    if support is None or np.linalg.norm(np.subtract(support["xy"], destination["xy"])) > .025:
        return _unknown("ambiguous_support")
    candidates = [p for p in parts if p["name"] == name]
    if package:
        # detect assigns *every* product label to every component.
        candidates = [p for p in candidates if p["score"] < 1.1]
    piece = _unique(candidates)
    if piece is None:
        return _unknown("ambiguous_piece")
    xy = np.asarray(piece["xy"], dtype=float)
    center = np.asarray(support["xy"])
    if (np.linalg.norm(xy-wrist[:2]) < .135 or np.linalg.norm(center-wrist[:2]) < .18
            or np.linalg.norm(xy-release_xy) > .30):
        return _unknown("occluded_or_remote")
    if package:
        if (max(source["score"], piece["score"]) > .72 or source.get("size") is None
                or piece.get("size") is None or support.get("size") is None):
            return _unknown("weak_product")
        if any(p["name"] in LABELS and p["name"] != name and
               np.linalg.norm(xy-p["xy"]) < .018 and p["score"] < piece["score"]+.22
               for p in parts):
            return _unknown("competing_label")
        size = np.asarray(piece["size"][:2])
        if np.max(np.abs(np.sort(size)-np.sort(source["size"][:2]))) > .014:
            return _unknown("shape_changed")
        radius = max(size)/2
        gap = max(abs(xy-center) - (np.asarray(support["size"][:2])+size)/2)
    else:
        radius = .061
        gap = np.linalg.norm(xy-center)-.14
    if not _visible(frame, table, piece, radius, piece["height"]+.016):
        return _unknown("piece_obscured")
    if np.linalg.norm(xy-center) < (.046 if package else .032):
        return dict(state="consistent", reason="center_aligned", xy=xy.tolist())
    if gap <= .018 or abs(piece["height"]-source["height"]) > .016:
        return _unknown("uncertain_separation")
    if not _visible(frame, table, support, .11 if package else .08, support["height"]+.018):
        return _unknown("support_obscured")
    if not package and not any(p.get("size") is None for p in candidates):
        return _unknown("missing_concave_rim")
    return dict(state="misplaced", reason="separate_footprints", xy=xy.tolist())
