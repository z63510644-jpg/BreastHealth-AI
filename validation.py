"""Input sanity checks based on Coimbra dataset min/max with a margin.
These software limits are not clinical reference ranges.
"""
import math

LAB_LIMITS = {
    "glucose": (32.0, 230.0),
    "insulin": (0.5, 70.0),
    "homa": (0.1, 30.0),
    "leptin": (0.5, 110.0),
    "adiponectin": (0.2, 46.0),
    "resistin": (0.5, 100.0),
    "mcp": (10.0, 2050.0),
}

def validate_lab_values(values):
    invalid = []
    for key, (lower, upper) in LAB_LIMITS.items():
        value = values.get(key)
        try:
            valid = value is not None and math.isfinite(float(value)) and lower <= float(value) <= upper
        except (TypeError, ValueError):
            valid = False
        if not valid:
            invalid.append(key)
    return invalid
