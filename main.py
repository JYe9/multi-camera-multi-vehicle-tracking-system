import argparse
import time
from config import *
from utils import calculate_direction
from multi_camera_tracker import MultiCameraTracker


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Target Multi-Camera Tracking using Ultralytics and Supervision"
    )
    
    # UAV1 arguments
    parser.add_argument(
        "--source_video_path_uav1",
        default=DEFAULT_SOURCE_VIDEO_PATH_UAV1,
        help="Path to the source video file for UAV1",
        type=str,
    )
    parser.add_argument(
        "--target_video_path_uav1",
        default=DEFAULT_TARGET_VIDEO_PATH_UAV1,
        help="Path to the target video file (output) for UAV1",
        type=str,
    )
    parser.add_argument(
        "--target_csv_path_uav1",
        default=DEFAULT_TARGET_CSV_PATH_UAV1,
        help="Path to the target csv file (output) for UAV1",
        type=str,
    )
    
    # UAV2 arguments
    parser.add_argument(
        "--source_video_path_uav2",
        default=DEFAULT_SOURCE_VIDEO_PATH_UAV2,
        help="Path to the source video file for UAV2",
        type=str,
    )
    parser.add_argument(
        "--target_video_path_uav2",
        default=DEFAULT_TARGET_VIDEO_PATH_UAV2,
        help="Path to the target video file (output) for UAV2",
        type=str,
    )
    parser.add_argument(
        "--target_csv_path_uav2",
        default=DEFAULT_TARGET_CSV_PATH_UAV2,
        help="Path to the target csv file (output) for UAV2",
        type=str,
    )
    
    # UAV3 arguments
    parser.add_argument(
        "--source_video_path_uav3",
        default=DEFAULT_SOURCE_VIDEO_PATH_UAV3,
        help="Path to the source video file for UAV3",
        type=str,
    )
    parser.add_argument(
        "--target_video_path_uav3",
        default=DEFAULT_TARGET_VIDEO_PATH_UAV3,
        help="Path to the target video file (output) for UAV3",
        type=str,
    )
    parser.add_argument(
        "--target_csv_path_uav3",
        default=DEFAULT_TARGET_CSV_PATH_UAV3,
        help="Path to the target csv file (output) for UAV3",
        type=str,
    )
    
    # Model parameters
    parser.add_argument(
        "--confidence_threshold",
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Confidence threshold for the model",
        type=float,
    )
    parser.add_argument(
        "--iou_threshold", 
        default=DEFAULT_IOU_THRESHOLD, 
        help="IOU threshold for the model", 
        type=float
    )
    parser.add_argument(
        "--model_path",
        default=DEFAULT_MODEL_PATH,
        help="Path to the object detection model",
        type=str
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    
    # Create multi-camera tracker
    tracker = MultiCameraTracker(
        model_path=args.model_path,
        confidence_threshold=args.confidence_threshold,
        iou_threshold=args.iou_threshold,
        query_folder=None  # Remove query vehicle functionality
    )
    
    # Setup each camera
    tracker.setup_camera(
        camera_id="UAV1",
        source_path=args.source_video_path_uav1,
        target_video_path=args.target_video_path_uav1,
        target_csv_path=args.target_csv_path_uav1,
        source_polygon=SOURCE_UAV1,
        x_scale=UAV1_X_SCALE,
        y_scale=UAV1_Y_SCALE
    )
    
    tracker.setup_camera(
        camera_id="UAV2",
        source_path=args.source_video_path_uav2,
        target_video_path=args.target_video_path_uav2,
        target_csv_path=args.target_csv_path_uav2,
        source_polygon=SOURCE_UAV2,
        x_scale=UAV2_X_SCALE,
        y_scale=UAV2_Y_SCALE
    )
    
    # Setup camera for UAV3
    tracker.setup_camera(
        camera_id="UAV3",
        source_path=args.source_video_path_uav3,
        target_video_path=args.target_video_path_uav3,
        target_csv_path=args.target_csv_path_uav3,
        source_polygon=SOURCE_UAV3,
        x_scale=UAV3_X_SCALE,
        y_scale=UAV3_Y_SCALE
    )
    
    # Process all videos
    print("Starting multi-camera tracking...")
    start_time = time.time()
    tracker.process_videos()
    end_time = time.time()
    
    print(f"Processing completed in {end_time - start_time:.2f} seconds")
