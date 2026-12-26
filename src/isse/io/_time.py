"""Validation of physical time metadata shared by trajectory writers."""

from math import isfinite
from numbers import Real

import numpy as np


def parse_physical_time(value: object, frame_index: int) -> float:
    """Return a finite physical time in fs without accepting booleans."""
    message = f"Frame {frame_index} time must be a finite real number or numeric string"
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, str)):
        raise ValueError(message)
    try:
        time = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if not isfinite(time):
        raise ValueError(message)
    return time
