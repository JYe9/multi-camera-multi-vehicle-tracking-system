import math
from config import DIRECTION_THRESHOLDS

def calculate_direction(dx, dy):
    angle = math.degrees(math.atan2(dy, dx))
    angle %= 360

    for start, end, direction in DIRECTION_THRESHOLDS:
        if start <= angle < end:
            return direction, angle

    return "E", angle  # Default case, should not occur with proper thresholds 