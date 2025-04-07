import supervision as sv
from collections import defaultdict

def setup_camera(self, camera_id, source_path, target_video_path, target_csv_path, source_polygon, x_scale, y_scale):
    """Setup a single camera with all necessary components"""
    # Get video info
    video_info = sv.VideoInfo.from_video_path(video_path=source_path)
    self.camera_info[camera_id] = {
        'video_info': video_info,
        'source_polygon': source_polygon,
        'x_scale': x_scale,
        'y_scale': y_scale,
        'source_path': source_path  # Store the source path for later use
    }
    
    # Create tracker for this camera
    self.trackers[camera_id] = sv.ByteTrack(
        frame_rate=video_info.fps, 
        track_activation_threshold=self.confidence_threshold
    )
    
    # Initialize coordinates dictionary for this camera
    self.coordinates[camera_id] = defaultdict(list)
    
    # Create annotators
    thickness = sv.calculate_optimal_line_thickness(resolution_wh=video_info.resolution_wh)
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=video_info.resolution_wh)
    
    self.annotators[camera_id] = {
        'trace': sv.TraceAnnotator(
            thickness=2,
            trace_length=video_info.fps * 2,
            position=sv.Position.BOTTOM_CENTER
        ),
        'label': sv.LabelAnnotator(
            text_scale=text_scale,
            text_thickness=thickness,
            text_position=sv.Position.TOP_CENTER
        ),
        'box': sv.BoxAnnotator(
            thickness=2
        )
    }
    
    # Create frame generator
    self.frame_generators[camera_id] = sv.get_video_frames_generator(source_path=source_path)
    
    # Create video and CSV sinks
    self.video_sinks[camera_id] = sv.VideoSink(target_video_path, video_info)
    self.csv_sinks[camera_id] = sv.CSVSink(target_csv_path) 