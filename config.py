# Video information
VIDEO_WIDTH = 3840
VIDEO_HEIGHT = 2160
VIDEO_FPS = 30
TOTAL_FRAMES = 1801

# Source polygons for each UAV
# https://polygonzone.roboflow.com/
SOURCE = [[0, 0], [3840, 0], [3840, 2160], [0, 2160]]  # Default source polygon

# Define source polygons for each UAV
SOURCE_UAV1 = [[0, 0], [3840, 0], [3840, 2160], [0, 2160]]  
SOURCE_UAV2 = [[0, 0], [3840, 0], [3840, 2160], [0, 2160]]  
SOURCE_UAV3 = [[0, 0], [3840, 0], [3840, 2160], [0, 2160]]  

# UAV metadata:
# https://ucy.sharepoint.com/:x:/r/sites/DronesTeamProjectManagement2/_layouts/15/Doc.aspx?sourcedoc=%7B9DA7A895-38E2-46F8-8039-5D49A7D53786%7D&file=camera_FOV.xlsx&wdOrigin=TEAMS-WEB.p2p_ns.rwc&action=default&mobileredirect=true
# Scale factors for each UAV (pixels per meter)
UAV_X_SCALE = 23.69  # pixels per meter
UAV_Y_SCALE = 24.70  # pixels per meter

# Scale factors for each UAV (may differ based on altitude and camera parameters)
UAV1_X_SCALE = 23.69  # pixels per meter for UAV1
UAV1_Y_SCALE = 24.70  # pixels per meter for UAV1
UAV2_X_SCALE = 23.69  # pixels per meter for UAV2
UAV2_Y_SCALE = 24.70  # pixels per meter for UAV2
UAV3_X_SCALE = 23.69  # pixels per meter for UAV3
UAV3_Y_SCALE = 24.70  # pixels per meter for UAV3

# Default file paths
# Input video paths
DEFAULT_SOURCE_VIDEO_PATH = ""
DEFAULT_SOURCE_VIDEO_PATH_UAV1 = "videos/uav1_1min_new.mp4"
DEFAULT_SOURCE_VIDEO_PATH_UAV2 = "videos/uav2_1min_new.mp4"
DEFAULT_SOURCE_VIDEO_PATH_UAV3 = "videos/uav3_1min_new.mp4"

# Output video paths
DEFAULT_TARGET_VIDEO_PATH = ""
DEFAULT_TARGET_VIDEO_PATH_UAV1 = "output_videos/1mins_UAV1_output.mp4"
DEFAULT_TARGET_VIDEO_PATH_UAV2 = "output_videos/1mins_UAV2_output.mp4"
DEFAULT_TARGET_VIDEO_PATH_UAV3 = "output_videos/1mins_UAV3_output.mp4"
# DEFAULT_TARGET_VIDEO_PATH_COMBINED = "data/output/1mins_COMBINED.mp4"

# CSV output paths
DEFAULT_TARGET_CSV_PATH = ""
DEFAULT_TARGET_CSV_PATH_UAV1 = "csv/1mins_UAV1.csv"
DEFAULT_TARGET_CSV_PATH_UAV2 = "csv/1mins_UAV2.csv"
DEFAULT_TARGET_CSV_PATH_UAV3 = "csv/1mins_UAV3.csv"
# DEFAULT_TARGET_CSV_PATH_COMBINED = "./1mins_COMBINED.csv"

DEFAULT_MODEL_PATH = "models_zoo/3UAVs.pt" # Currently supports YOLOv11 models "traffic_yolov11m.pt"

# Model parameters
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_IOU_THRESHOLD = 0.5

# Direction thresholds
DIRECTION_THRESHOLDS = [
    (22.5, 67.5, "NE"),
    (67.5, 112.5, "S"),
    (112.5, 157.5, "NW"),
    (157.5, 202.5, "W"),
    (202.5, 247.5, "SW"),
    (247.5, 292.5, "N"),
    (292.5, 337.5, "SE"),
    (337.5, 360, "E"),
    (0, 22.5, "E")
]