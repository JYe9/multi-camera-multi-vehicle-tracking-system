import argparse
import os
import glob
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
from tqdm import tqdm

def parse_arguments():
    parser = argparse.ArgumentParser(description="Extract vehicle images from multiple videos using YOLO")
    
    parser.add_argument(
        "--model_path",
        default="MTMCT/models_zoo/3UAVs.pt",
        help="Path to the YOLO model",
        type=str,
    )
    
    parser.add_argument(
        "--videos_folder",
        default="MTMCT/videos",
        help="Path to folder containing input videos",
        type=str,
    )
    
    parser.add_argument(
        "--output_folder",
        default="vehicle_images",
        help="Path to save extracted vehicle images",
        type=str,
    )
    
    parser.add_argument(
        "--confidence_threshold",
        default=0.4,
        help="Confidence threshold for detections",
        type=float,
    )
    
    parser.add_argument(
        "--iou_threshold",
        default=0.4,
        help="IOU threshold for NMS",
        type=float,
    )
    
    parser.add_argument(
        "--skip_frames",
        default=30,
        help="Number of frames to skip between extractions",
        type=int,
    )
    
    parser.add_argument(
        "--sample_limit",
        default=100,
        help="Maximum number of vehicle images to extract per video",
        type=int,
    )
    
    parser.add_argument(
        "--total_limit",
        default=200,
        help="Maximum total number of vehicle images to extract across all videos",
        type=int,
    )
    
    parser.add_argument(
        "--video_pattern",
        default="*.mp4",
        help="Pattern to match video files",
        type=str,
    )
    
    return parser.parse_args()

def extract_vehicles_from_video(
    model,
    video_path,
    output_folder,
    confidence_threshold=0.4,
    iou_threshold=0.4,
    skip_frames=30,
    sample_limit=100,
    start_id=1
):
    # Open video
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"Processing video: {video_path}")
    print(f"Total frames: {total_frames}, FPS: {fps}")
    
    # Initialize tracking dictionary to store the best detection for each track
    vehicles = {}
    next_id = start_id
    
    # Initialize ByteTrack tracker
    video_info = sv.VideoInfo.from_video_path(video_path=video_path)
    tracker = sv.ByteTrack(
        frame_rate=video_info.fps,
        track_activation_threshold=confidence_threshold
    )
    
    # Process video frames
    frame_idx = 0
    extracted_count = 0
    
    progress_bar = tqdm(total=min(total_frames, sample_limit * skip_frames))
    
    while cap.isOpened() and extracted_count < sample_limit:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process every skip_frames
        if frame_idx % skip_frames == 0:
            # Run detection and tracking
            result = model(frame)[0]
            detections = sv.Detections.from_ultralytics(result)
            detections = detections[detections.confidence > confidence_threshold]
            detections = detections.with_nms(threshold=iou_threshold)
            detections = tracker.update_with_detections(detections=detections)
            
            # Process each detection
            for i, (tracker_id, confidence) in enumerate(zip(detections.tracker_id, detections.confidence)):
                # If we already have this vehicle but with lower confidence, update it
                if tracker_id in vehicles:
                    if confidence > vehicles[tracker_id]['confidence']:
                        # Extract bounding box
                        x1, y1, x2, y2 = detections.xyxy[i]
                        
                        # Crop vehicle image
                        vehicle_img = frame[int(y1):int(y2), int(x1):int(x2)]
                        
                        # Update vehicle information
                        vehicles[tracker_id] = {
                            'image': vehicle_img,
                            'confidence': confidence,
                            'frame_idx': frame_idx,
                            'global_id': vehicles[tracker_id]['global_id']
                        }
                else:
                    # This is a new vehicle
                    # Extract bounding box
                    x1, y1, x2, y2 = detections.xyxy[i]
                    
                    # Crop vehicle image
                    vehicle_img = frame[int(y1):int(y2), int(x1):int(x2)]
                    
                    # Store vehicle information
                    vehicles[tracker_id] = {
                        'image': vehicle_img,
                        'confidence': confidence,
                        'frame_idx': frame_idx,
                        'global_id': next_id
                    }
                    
                    # Increment ID counter
                    next_id += 1
                    extracted_count += 1
        
        frame_idx += 1
        progress_bar.update(1)
        
        # Break if we have enough samples
        if extracted_count >= sample_limit:
            break
    
    progress_bar.close()
    cap.release()
    
    print(f"Total vehicles tracked in this video: {len(vehicles)}")
    
    # Save vehicle images
    saved_count = 0
    new_vehicle_ids = []
    
    for tracker_id, data in vehicles.items():
        global_id = data['global_id']
        vehicle_img = data['image']
        
        # Skip if image is too small
        if vehicle_img.shape[0] < 20 or vehicle_img.shape[1] < 20:
            continue
        
        # Save image
        image_path = os.path.join(output_folder, f"{global_id}.jpg")
        cv2.imwrite(image_path, vehicle_img)
        saved_count += 1
        new_vehicle_ids.append(global_id)
    
    print(f"Successfully saved {saved_count} vehicle images from this video")
    return saved_count, next_id, new_vehicle_ids

def extract_vehicles_multi(
    model_path,
    videos_folder,
    output_folder,
    confidence_threshold=0.4,
    iou_threshold=0.4,
    skip_frames=30,
    sample_limit=100,
    total_limit=200,
    video_pattern="*.mp4"
):
    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Load YOLO model
    print(f"Loading YOLO model from {model_path}...")
    model = YOLO(model_path)
    
    # Find all video files
    video_paths = glob.glob(os.path.join(videos_folder, video_pattern))
    print(f"Found {len(video_paths)} videos in {videos_folder}")
    
    if not video_paths:
        print(f"No videos found in {videos_folder} matching pattern {video_pattern}")
        return 0
    
    # Process each video
    total_saved = 0
    next_id = 1
    all_vehicle_ids = []
    
    for video_path in video_paths:
        # Break if we've reached the total limit
        if total_saved >= total_limit:
            break
        
        # Calculate remaining samples to extract
        remaining = total_limit - total_saved
        current_limit = min(sample_limit, remaining)
        
        # Extract vehicles from this video
        saved_count, next_id, new_vehicle_ids = extract_vehicles_from_video(
            model=model,
            video_path=video_path,
            output_folder=output_folder,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            skip_frames=skip_frames,
            sample_limit=current_limit,
            start_id=next_id
        )
        
        total_saved += saved_count
        all_vehicle_ids.extend(new_vehicle_ids)
        
        print(f"Progress: {total_saved}/{total_limit} vehicles extracted")
    
    print(f"Extraction complete. Total of {total_saved} vehicle images saved to {output_folder}")
    
    # Create a txt file with all vehicle IDs
    with open(os.path.join(output_folder, "vehicle_ids.txt"), "w") as f:
        for vehicle_id in all_vehicle_ids:
            f.write(f"{vehicle_id}\n")
    
    return total_saved

if __name__ == "__main__":
    args = parse_arguments()
    
    extract_vehicles_multi(
        model_path=args.model_path,
        videos_folder=args.videos_folder,
        output_folder=args.output_folder,
        confidence_threshold=args.confidence_threshold,
        iou_threshold=args.iou_threshold,
        skip_frames=args.skip_frames,
        sample_limit=args.sample_limit,
        total_limit=args.total_limit,
        video_pattern=args.video_pattern
    ) 