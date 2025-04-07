import cv2
import math
import numpy as np
from ultralytics import YOLO
import supervision as sv
import time
import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor
import traceback
from collections import defaultdict

from utils import calculate_direction

class MultiCameraTracker:
    def __init__(self, model_path, confidence_threshold, iou_threshold, query_folder=None):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        
        # Create trackers for each camera
        self.trackers = {}
        self.coordinates = {}
        self.camera_info = {}
        self.annotators = {}
        self.frame_generators = {}
        self.video_sinks = {}
        self.csv_sinks = {}
        
        # Add locks for thread safety
        self.frame_lock = threading.Lock()
        self.global_id_lock = threading.Lock()
        
        # Add dictionaries for tracking
        self.last_known_positions = defaultdict(dict)  # Last known position of each vehicle
        self.vehicle_history = defaultdict(list)  # Historical positions for each vehicle
        self.camera_transitions = defaultdict(list)  # Track camera transitions for each vehicle
        
        # Add road-specific parameters
        self.road_direction = {
            "UAV1": "right_to_left",
            "UAV2": "right_to_left",
            "UAV3": "right_to_left"
        }
        
        # 中间的Y坐标，用于分隔上下车道
        middle_y = 1225  # 700和1750的中间值
        
        # Define overlap regions, focusing on areas between cameras
        # 将每个重叠区域分为上下两个部分
        self.overlap_regions = {
            "UAV1_UAV2": {
                # UAV1上部分重叠区域（从右向左方向）- 向下移动130像素
                "UAV1_upper": [(3000, 830), (3840, 830), (3840, middle_y + 130), (3000, middle_y + 130)],
                # UAV1下部分重叠区域（从左向右方向）- 向下移动130像素
                "UAV1_lower": [(3000, middle_y + 130), (3840, middle_y + 130), (3840, 1880), (3000, 1880)],
                # UAV2左侧上部分重叠区域（从右向左方向）
                "UAV2_left_upper": [(0, 700), (840, 700), (840, middle_y), (0, middle_y)],
                # UAV2左侧下部分重叠区域（从左向右方向）
                "UAV2_left_lower": [(0, middle_y), (840, middle_y), (840, 1750), (0, 1750)],
                "transition_time": 3.0  # Expected time (seconds) for vehicles to pass through overlap region
            },
            "UAV2_UAV3": {
                # UAV2右侧上部分重叠区域（从右向左方向）- 向下移动230像素
                "UAV2_right_upper": [(3000, 930), (3840, 930), (3840, middle_y + 230), (3000, middle_y + 230)],
                # UAV2右侧下部分重叠区域（从左向右方向）- 向下移动230像素
                "UAV2_right_lower": [(3000, middle_y + 230), (3840, middle_y + 230), (3840, 1980), (3000, 1980)],
                # UAV3上部分重叠区域（从右向左方向）- 向上移动250像素
                "UAV3_upper": [(0, 450), (840, 450), (840, middle_y - 250), (0, middle_y - 250)],
                # UAV3下部分重叠区域（从左向右方向）- 向上移动250像素
                "UAV3_lower": [(0, middle_y - 250), (840, middle_y - 250), (840, 1500), (0, 1500)],
                "transition_time": 3.0  # Expected time (seconds) for vehicles to pass through overlap region
            }
        }
        
        # Camera region definitions using the same coordinates as overlap_regions
        self.camera_regions = {
            "UAV1": {
                "overlap_next_upper": [(3000, 830), (3840, 830), (3840, middle_y + 130), (3000, middle_y + 130)],   # 上部分重叠区域 - 向下移动130像素
                "overlap_next_lower": [(3000, middle_y + 130), (3840, middle_y + 130), (3840, 1880), (3000, 1880)]   # 下部分重叠区域 - 向下移动130像素
            },
            "UAV2": {
                "overlap_prev_upper": [(0, 700), (840, 700), (840, middle_y), (0, middle_y)],         # 左侧上部分重叠区域
                "overlap_prev_lower": [(0, middle_y), (840, middle_y), (840, 1750), (0, 1750)],         # 左侧下部分重叠区域
                "overlap_next_upper": [(3000, 930), (3840, 930), (3840, middle_y + 230), (3000, middle_y + 230)],   # 右侧上部分重叠区域 - 向下移动230像素
                "overlap_next_lower": [(3000, middle_y + 230), (3840, middle_y + 230), (3840, 1980), (3000, 1980)]   # 右侧下部分重叠区域 - 向下移动230像素
            },
            "UAV3": {
                "overlap_prev_upper": [(0, 450), (840, 450), (840, middle_y - 250), (0, middle_y - 250)],          # 上部分重叠区域 - 向上移动250像素
                "overlap_prev_lower": [(0, middle_y - 250), (840, middle_y - 250), (840, 1500), (0, 1500)]          # 下部分重叠区域 - 向上移动250像素
            }
        }
        
        # Track vehicle status in overlap regions
        self.vehicles_in_overlap = defaultdict(dict)  # global_id -> {camera_id: timestamp, ...}
        
        # Track vehicle exit/entry records
        self.vehicle_transitions = defaultdict(list)  # global_id -> [(exit_camera, exit_time, exit_pos), ...]
        
        # Vehicles entering overlap regions and their timestamps
        self.overlap_entry_times = defaultdict(dict)  # {(camera, region): {global_id: timestamp}}
        
        # Camera relationships
        self.next_camera = {"UAV1": "UAV2", "UAV2": "UAV3", "UAV3": None}
        self.prev_camera = {"UAV1": None, "UAV2": "UAV1", "UAV3": "UAV2"}
        
        # Cross-camera vehicle matching configuration
        self.match_timeout = 5.0  # Cross-camera matching timeout (seconds)
        self.waiting_vehicles = defaultdict(list)  # camera_id -> [(global_id, timestamp, position, metadata), ...]
        
        # Track all vehicle metadata
        self.vehicle_metadata = defaultdict(dict)  # global_id -> {type, color, size, ...}
        
        # Track vehicle status in each camera
        self.vehicle_status = defaultdict(dict)  # global_id -> {camera_id: "active"/"exited"/"entered", ...}
        
        # Track new vehicle pending status
        self.pending_vehicles = defaultdict(list)  # camera_id -> [(tracker_id, position, timestamp), ...]
        self.pending_timeout = 1.0  # Pending status timeout (seconds)
        
        # Track vehicles in entry/exit regions
        self.region_vehicles = defaultdict(lambda: defaultdict(set))  # camera -> region -> set of vehicle IDs
        
        # Track new vehicles
        self.new_vehicles = defaultdict(set)  # camera -> set of new vehicle IDs
        
        # Track vehicle entry/exit times
        self.vehicle_entry_times = defaultdict(dict)  # global_id -> camera -> entry_time
        self.vehicle_exit_times = defaultdict(dict)  # global_id -> camera -> exit_time
        
        # Track vehicle direction
        self.vehicle_direction = defaultdict(str)  # global_id -> direction ("left_to_right" or "right_to_left")
        
        # Global ID mapping for cross-camera tracking
        self.camera_tracker_to_global = {}  # {camera_id}_{tracker_id} -> global_id
        self.global_id_mapping = self.camera_tracker_to_global
        
        # Global ID mapping for cross-camera tracking
        self.global_vehicle_info = defaultdict(dict)  # Stores info for each global ID
        self.active_vehicles = set()  # Set of currently active global IDs
        
        # Add a counter for generating unique global IDs
        self.next_global_id = 1
        
        # Store camera processing order
        self.camera_order = ["UAV1", "UAV2", "UAV3"]
        # Store initialization status for each camera
        self.camera_initialized = {cam: False for cam in self.camera_order}

from multi_camera_tracker_setup import setup_camera
from multi_camera_tracker_regions import _is_in_region, _update_region_tracking
from multi_camera_tracker_processing import (process_frame, process_camera_thread, 
                                           visualize_frames, _initialize_camera_ids,
                                           _cleanup_waiting_vehicles, process_videos)

MultiCameraTracker.setup_camera = setup_camera
MultiCameraTracker._is_in_region = _is_in_region
MultiCameraTracker._update_region_tracking = _update_region_tracking
MultiCameraTracker.process_frame = process_frame
MultiCameraTracker.process_camera_thread = process_camera_thread
MultiCameraTracker.visualize_frames = visualize_frames
MultiCameraTracker._initialize_camera_ids = _initialize_camera_ids
MultiCameraTracker._cleanup_waiting_vehicles = _cleanup_waiting_vehicles
MultiCameraTracker.process_videos = process_videos

# 添加简单的跨相机ID匹配逻辑
from multi_camera_tracker_simple_matching import (_simple_cross_camera_matching, 
                                                 _assign_id_from_queue,
                                                 _cleanup_used_ids)

MultiCameraTracker._simple_cross_camera_matching = _simple_cross_camera_matching
MultiCameraTracker._assign_id_from_queue = _assign_id_from_queue
MultiCameraTracker._cleanup_used_ids = _cleanup_used_ids 