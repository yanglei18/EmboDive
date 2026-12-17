"""Source occupancy from two calibrated top-down RGB-D observations."""
import numpy as np


def _sample(frame, table, xy, level):
    """Project world points using pro160_vision's row=x, column=y convention."""
    rgb, depth, z, f, shift = frame
    shape = np.asarray(depth.shape)
    distance = float(z - table) - level
    if np.any(distance <= 0):
        return None
    pixels = (xy - shift) * (shape[0] * f / distance)[..., None] + shape / 2
    if not np.isfinite(pixels).all() or (pixels < 0).any() or (pixels >= shape).any():
        return None
    row, col = pixels.astype(np.intp).T
    d = depth[row, col]
    if not np.isfinite(d).all() or np.any(d <= 0):
        return None
    return z - table - d, rgb[row, col, :3].astype(np.float32)


def verify_pick(reference, current, table, source, wrist):
    """Only retained authorizes a retry. Departed does not establish possession."""
    def verdict(state, reason, **evidence):
        return dict(state=state, reason=reason, **evidence)

    if reference is None or current is None or wrist is None:
        return verdict("unknown", "missing_observation")
    xy = np.asarray(source["xy"], dtype=float)
    top = float(source["height"])
    size = source.get("size")
    if size is None:
        radius = {"bowl": .062, "plate": .074, "mug": .052}.get(source["name"], .034)
        half = np.full(2, radius)
    else:
        half = np.clip(np.asarray(size)[:2] * .5 + .004, .016, .078)
    separation = float(np.linalg.norm(np.asarray(wrist)[:2] - xy))
    if not np.isfinite([separation, top, table]).all() or top < .008:
        return verdict("unknown", "invalid_geometry")
    if separation < max(half) + .060:
        return verdict("unknown", "wrist_near_source")

    # Constant work at either resolution. A hollow vessel may expose the table
    # through its center, so measure the original upper surface, including rims.
    grid = np.linspace(-1., 1., 41)
    points = xy + np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2) * half
    before = _sample(reference, table, points, top)
    after = _sample(current, table, points, top)
    if before is None or after is None:
        return verdict("unknown", "incomplete_view")
    old, color = before
    new, _ = after
    tolerance = min(.012, max(.004, top * .12))
    if np.any(old > top + tolerance) or np.any(new > top + tolerance):
        return verdict("unknown", "foreground_occlusion")
    mask = old >= max(.006, top * .68)
    count = int(mask.sum())
    if count < 30 or np.count_nonzero(old >= top - tolerance) < 12:
        return verdict("unknown", "weak_reference", samples=count)

    # Reproject each reference ray at its measured surface height to account
    # for parallax when the camera moves between captures.
    surface = old[mask]
    shift = np.asarray(reference[4])
    scale = (reference[2] - table - surface) / (reference[2] - table - top)
    world = shift + (points[mask] - shift) * scale[:, None]
    measured = _sample(current, table, world, surface)
    if measured is None:
        return verdict("unknown", "incomplete_surface")
    height, rgb = measured
    if np.any(height > top + tolerance) or np.any(height < -.008):
        return verdict("unknown", "unreliable_depth")
    similar = np.abs(height - surface) <= tolerance
    appearance = np.abs(rgb - color[mask]).mean(axis=1) <= 36
    overlap = float(similar.mean())
    match = float((similar & appearance).mean())
    clear = float((height <= .004).mean())
    evidence = dict(samples=count, overlap=overlap, match=match, clear=clear)
    if overlap >= .75 and match >= .65:
        return verdict("retained", "matching_surface", **evidence)
    if clear >= .85 and overlap <= .08:
        return verdict("departed", "table_exposed", **evidence)
    return verdict("unknown", "ambiguous_surface", **evidence)
