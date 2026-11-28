DRY_RUN = True
CAMERA_SOURCE = 0   # or "data/clip.mp4"

# Yellow tape (target zone)
ZONE_LOWER = (20, 100, 120)
ZONE_UPPER = (35, 255, 255)

# Object to place: orange to start with
OBJECT_LOWER = (3, 150, 100)
OBJECT_UPPER = (15, 255, 255)

MIN_OBJECT_AREA = 1500
MIN_ZONE_AREA = 5000
BORDER_MARGIN_PX = 15   # touching the tape still counts as success

MAX_CORRECTION_PIXELS = 25
MAX_ATTEMPTS = 2
