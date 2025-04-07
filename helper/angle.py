import math


def calculate_direction(x0, y0, x1, y1):
    # Calculate the angle between points (x0, y0) and (x1, y1)
    dx = x1 - x0
    dy = y1 - y0
    angle = math.degrees(math.atan2(dy, dx))

    # Adjust angle to be between 0 and 360 degrees
    angle %= 360

    # Determine the direction based on the angle
    if 22.5 <= angle < 67.5:
        return "NE"  # Northeast
    elif 67.5 <= angle < 112.5:
        return "N"  # North
    elif 112.5 <= angle < 157.5:
        return "NW"  # Northwest
    elif 157.5 <= angle < 202.5:
        return "W"  # West
    elif 202.5 <= angle < 247.5:
        return "SW"  # Southwest
    elif 247.5 <= angle < 292.5:
        return "S"  # South
    elif 292.5 <= angle < 337.5:
        return "SE"  # Southeast
    else:
        return "E"  # East


# # Example usage:
# x0, y0 = 100, 100
# x1, y1 = 200, 200
# direction = calculate_direction(x0, y0, x1, y1)
# print("Direction:", direction)
