"""Camera image-to-observation mapping and measured-state interpolation."""

import numpy as np


def interpolate_states(state_ms, q, query_ms, max_skew_ms):
    """Return (interpolated q or None, left index, right index, max gap to a bracket)."""
    state_ms = np.asarray(state_ms)
    if len(state_ms) != len(q) or not np.isfinite(state_ms).all() or np.any(np.diff(state_ms) <= 0):
        raise ValueError("Robot timestamps must be finite and strictly increasing")
    for time in query_ms:
        right = int(np.searchsorted(state_ms, time))
        if right < len(q) and state_ms[right] == time:
            yield q[right], right, right, 0.0
        elif right in (0, len(q)) or not np.isfinite(time):
            yield None, None, None, None
        else:
            left = right - 1
            before, after = time - state_ms[left], state_ms[right] - time
            gap = float(max(before, after))
            interp = q[left] + (q[right] - q[left]) * before / (before + after)
            yield interp if gap <= max_skew_ms else None, left, right, gap


def image_mapping(obs_ms, image_ms=None, frame_count=None):
    if image_ms is None:
        if frame_count != len(obs_ms) or np.any(np.diff(obs_ms) <= 0):
            raise ValueError(f"Cannot verify one-to-one MP4 index mapping: {frame_count} video frames, "
                             f"{len(obs_ms)} observations, or duplicate observed timestamps. Use timestamped SVO.")
        return {index: index for index in range(frame_count)}
    image_times = np.asarray(image_ms)
    if np.any(np.diff(image_times) <= 0):
        raise ValueError("Duplicate or nonmonotonic camera timestamps in recording")
    unique_times, counts = np.unique(obs_ms, return_counts=True)
    duplicated = set(unique_times[counts > 1])
    by_time = {int(timestamp): index for index, timestamp in enumerate(image_times)}
    return {index: by_time[int(timestamp)] for index, timestamp in enumerate(obs_ms)
            if timestamp not in duplicated and int(timestamp) in by_time}
