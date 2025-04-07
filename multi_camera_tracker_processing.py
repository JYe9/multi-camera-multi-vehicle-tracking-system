import cv2
import numpy as np
import supervision as sv
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
import contextlib
from collections import defaultdict

from utils import calculate_direction

def process_frame(self, camera_id, frame, frame_index):
    """Process a single frame from a single camera"""
    try:
        # Get camera-specific information
        video_info = self.camera_info[camera_id]['video_info']
        source_polygon = self.camera_info[camera_id]['source_polygon']
        x_scale = self.camera_info[camera_id]['x_scale']
        y_scale = self.camera_info[camera_id]['y_scale']
        current_time = frame_index / video_info.fps
        
        # Run detection and tracking
        result = self.model(frame)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = detections[detections.confidence > self.confidence_threshold]
        detections = detections.with_nms(threshold=self.iou_threshold)
        detections = self.trackers[camera_id].update_with_detections(detections=detections)
        
        # Get anchor points
        points = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
        points = points.astype(int)
        
        # Check if points and detection IDs match in length
        if len(points) != len(detections.tracker_id):
            print(f"Warning: Number of points ({len(points)}) doesn't match number of tracker IDs ({len(detections.tracker_id)})")
            # Ensure they have the same length
            min_len = min(len(points), len(detections.tracker_id))
            points = points[:min_len]
            tracker_ids = detections.tracker_id[:min_len]
        else:
            tracker_ids = detections.tracker_id
        
        # Update tracking info and assign global IDs
        labels = []
        colors = []
        
        for i, (tracker_id, point) in enumerate(zip(tracker_ids, points)):
            try:
                x, y = point
                
                # Update coordinate history
                self.coordinates[camera_id][tracker_id].append((x, y))
                
                # Calculate speed and direction
                speed = 0
                direction = "unknown"
                if len(self.coordinates[camera_id][tracker_id]) >= 2:
                    coordinate_start = self.coordinates[camera_id][tracker_id][-1]
                    coordinate_end = self.coordinates[camera_id][tracker_id][0]
                    dx = coordinate_start[0] - coordinate_end[0]
                    dy = coordinate_start[1] - coordinate_end[1]
                    
                    # Convert to real-world distance
                    real_world_dx = dx / x_scale
                    real_world_dy = dy / y_scale
                    
                    # Calculate real-world distance
                    real_world_distance = np.sqrt(real_world_dx ** 2 + real_world_dy ** 2)
                    
                    # Calculate direction
                    direction, angle = calculate_direction(dx, dy)
                    
                    # Calculate time (seconds)
                    time_elapsed = len(self.coordinates[camera_id][tracker_id]) / video_info.fps
                    
                    # Calculate speed (km/h)
                    if time_elapsed > 0:
                        speed = (real_world_distance / time_elapsed) * 3.6
                
                # Safely get current detection
                current_detection = None
                try:
                    if hasattr(detections, '__getitem__'):
                        mask = detections.tracker_id == tracker_id
                        if np.any(mask):
                            current_detection = detections[mask]
                except Exception as e:
                    print(f"Error getting detection object: {str(e)}")
                
                # Check if already has global ID
                camera_tracker_id = f"{camera_id}_{tracker_id}"
                if camera_tracker_id in self.global_id_mapping:
                    global_id = self.global_id_mapping[camera_tracker_id]
                else:
                    # 检查是否有来自等待队列的ID可分配
                    assigned_id = self._assign_id_from_queue(camera_id, tracker_id)
                    
                    if assigned_id is not None:
                        # 使用从队列分配的ID
                        global_id = assigned_id
                        self.global_id_mapping[camera_tracker_id] = global_id
                        print(f"Using ID {global_id} from queue for vehicle {tracker_id} in {camera_id}")
                    else:
                        # 没有可用的ID，分配新ID
                        with self.global_id_lock:
                            global_id = self.next_global_id
                            self.next_global_id += 1
                            self.global_id_mapping[camera_tracker_id] = global_id
                            print(f"Assigned new ID {global_id} to vehicle {tracker_id} in {camera_id}")
                
                # Update vehicle info and metadata
                self.global_vehicle_info[global_id] = {
                    'last_seen_frame': frame_index,
                    'last_seen_camera': camera_id,
                    'coordinates': self.coordinates[camera_id][tracker_id].copy(),
                    'speed': speed,
                    'direction': direction
                }
                
                # Save/update metadata
                self.vehicle_metadata[global_id] = {
                    'speed': speed,
                    'direction': direction,
                    'position': (x, y),
                    'last_seen': time.time()
                }
                
                # Update history
                self.vehicle_history[global_id].append((x, y))
                if len(self.vehicle_history[global_id]) > 10:
                    self.vehicle_history[global_id].pop(0)
                
                self.last_known_positions[global_id] = (x, y)
                
                # 检查是否在重叠区域
                is_in_overlap_region = False
                middle_y = 1225  # 与MultiCameraTracker初始化中的middle_y保持一致
                
                if camera_id == "UAV1":
                    # UAV1的重叠区域已向下移动130像素
                    middle_y_uav1 = middle_y + 130
                    is_upper = y < middle_y_uav1
                    
                    if is_upper and self._is_in_region((x, y), camera_id, "overlap_next_upper"):
                        is_in_overlap_region = True
                    elif not is_upper and self._is_in_region((x, y), camera_id, "overlap_next_lower"):
                        is_in_overlap_region = True
                elif camera_id == "UAV2":
                    # UAV2左侧使用标准middle_y，右侧向下移动230像素
                    is_in_left_side = x < (3840 / 2)  # 判断是在左半边还是右半边
                    
                    if is_in_left_side:
                        is_upper = y < middle_y
                        
                        if is_upper and self._is_in_region((x, y), camera_id, "overlap_prev_upper"):
                            is_in_overlap_region = True
                        elif not is_upper and self._is_in_region((x, y), camera_id, "overlap_prev_lower"):
                            is_in_overlap_region = True
                    else:  # 右半边
                        middle_y_uav2_right = middle_y + 230
                        is_upper = y < middle_y_uav2_right
                        
                        if is_upper and self._is_in_region((x, y), camera_id, "overlap_next_upper"):
                            is_in_overlap_region = True
                        elif not is_upper and self._is_in_region((x, y), camera_id, "overlap_next_lower"):
                            is_in_overlap_region = True
                elif camera_id == "UAV3":
                    # UAV3的重叠区域已向上移动250像素
                    middle_y_uav3 = middle_y - 250
                    is_upper = y < middle_y_uav3
                    
                    if is_upper and self._is_in_region((x, y), camera_id, "overlap_prev_upper"):
                        is_in_overlap_region = True
                    elif not is_upper and self._is_in_region((x, y), camera_id, "overlap_prev_lower"):
                        is_in_overlap_region = True
                
                # 应用简单的跨相机匹配逻辑
                self._simple_cross_camera_matching(camera_id, global_id, is_in_overlap_region, current_time)
                
                # Update region tracking
                self._update_region_tracking(camera_id, global_id, (x, y), current_time)
                
                # Determine vehicle status
                status = self.vehicle_status.get(global_id, {}).get(camera_id, "active")
                
                # Set color based on status
                color = sv.Color.GREEN  # Default color
                if status == "new_entry":
                    color = sv.Color.BLUE  # Newly entered vehicles are blue
                elif status == "exiting":
                    color = sv.Color.RED  # Exiting vehicles are red
                
                # Add ID and status labels
                label = f"ID:{global_id}"
                
                if len(self.coordinates[camera_id][tracker_id]) < video_info.fps / 2:
                    labels.append(label)
                    colors.append(color)
                else:
                    # Update label with speed and direction
                    if speed > 2:
                        label = f"ID:{global_id} {int(speed)}km/h {direction}"
                    else:
                        label = f"ID:{global_id} (Stop)"
                    
                    labels.append(label)
                    colors.append(color)
                    
                    # Add custom data to CSV
                    try:
                        custom_data = {
                            "frame_index": frame_index,
                            "speed": int(speed),
                            "global_id": global_id,
                            "camera_id": camera_id,
                            "status": status
                        }
                        
                        if hasattr(detections, '__getitem__'):
                            mask = detections.tracker_id == tracker_id
                            if np.any(mask):
                                self.csv_sinks[camera_id].append(detections[mask], custom_data)
                    except Exception as e:
                        print(f"Error adding CSV data: {str(e)}")
            
            except Exception as e:
                print(f"Error processing tracker ID {tracker_id}: {str(e)}")
        
        # Ensure we have at least some content for visualization
        if not labels:
            labels = [f"Camera {camera_id}: No tracking"]
            colors = [sv.Color.WHITE]
        
        # Annotate frame
        annotated_frame = frame.copy()
        
        # Draw camera polygons and regions
        try:
            # Draw camera boundary
            annotated_frame = sv.draw_polygon(
                scene=annotated_frame, 
                polygon=np.array(source_polygon), 
                color=sv.Color.BLUE,
                thickness=2
            )
            
            # 绘制上部分重叠区域 (Upper overlap regions)
            if "overlap_next_upper" in self.camera_regions[camera_id]:
                overlap_polygon = np.array(self.camera_regions[camera_id]["overlap_next_upper"])
                # Create semi-transparent mask
                overlay = annotated_frame.copy()
                cv2.fillPoly(overlay, [overlap_polygon], (0, 255, 255))  # Yellow fill
                # Apply transparency
                alpha = 0.4
                cv2.addWeighted(overlay, alpha, annotated_frame, 1 - alpha, 0, annotated_frame)
                # Draw boundary
                annotated_frame = sv.draw_polygon(
                    scene=annotated_frame, 
                    polygon=overlap_polygon, 
                    color=sv.Color.YELLOW,
                    thickness=3
                )
                # Add text label
                cv2.putText(
                    annotated_frame,
                    f"Upper overlap ({camera_id}-{self.next_camera[camera_id]})",
                    (overlap_polygon[0][0] + 10, overlap_polygon[0][1] + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),  # Yellow text
                    2
                )
            
            # 绘制下部分重叠区域 (Lower overlap regions)
            if "overlap_next_lower" in self.camera_regions[camera_id]:
                overlap_polygon = np.array(self.camera_regions[camera_id]["overlap_next_lower"])
                # Create semi-transparent mask
                overlay = annotated_frame.copy()
                cv2.fillPoly(overlay, [overlap_polygon], (0, 255, 255))  # Yellow fill
                # Apply transparency
                alpha = 0.4
                cv2.addWeighted(overlay, alpha, annotated_frame, 1 - alpha, 0, annotated_frame)
                # Draw boundary
                annotated_frame = sv.draw_polygon(
                    scene=annotated_frame, 
                    polygon=overlap_polygon, 
                    color=sv.Color.YELLOW,
                    thickness=3
                )
                # Add text label
                cv2.putText(
                    annotated_frame,
                    f"Lower overlap ({camera_id}-{self.next_camera[camera_id]})",
                    (overlap_polygon[0][0] + 10, overlap_polygon[0][1] + 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),  # Yellow text
                    2
                )
                
            # 绘制上部分前一相机重叠区域 (Upper previous overlap regions)
            if "overlap_prev_upper" in self.camera_regions[camera_id]:
                overlap_polygon = np.array(self.camera_regions[camera_id]["overlap_prev_upper"])
                # Create semi-transparent mask
                overlay = annotated_frame.copy()
                cv2.fillPoly(overlay, [overlap_polygon], (0, 255, 255))  # Yellow fill
                # Apply transparency
                alpha = 0.4
                cv2.addWeighted(overlay, alpha, annotated_frame, 1 - alpha, 0, annotated_frame)
                # Draw boundary
                annotated_frame = sv.draw_polygon(
                    scene=annotated_frame, 
                    polygon=overlap_polygon, 
                    color=sv.Color.YELLOW,
                    thickness=3
                )
                # Add text label
                cv2.putText(
                    annotated_frame,
                    f"Upper overlap ({self.prev_camera[camera_id]}-{camera_id})",
                    (overlap_polygon[0][0] + 10, overlap_polygon[0][1] + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),  # Yellow text
                    2
                )
            
            # 绘制下部分前一相机重叠区域 (Lower previous overlap regions)
            if "overlap_prev_lower" in self.camera_regions[camera_id]:
                overlap_polygon = np.array(self.camera_regions[camera_id]["overlap_prev_lower"])
                # Create semi-transparent mask
                overlay = annotated_frame.copy()
                cv2.fillPoly(overlay, [overlap_polygon], (0, 255, 255))  # Yellow fill
                # Apply transparency
                alpha = 0.4
                cv2.addWeighted(overlay, alpha, annotated_frame, 1 - alpha, 0, annotated_frame)
                # Draw boundary
                annotated_frame = sv.draw_polygon(
                    scene=annotated_frame, 
                    polygon=overlap_polygon, 
                    color=sv.Color.YELLOW,
                    thickness=3
                )
                # Add text label
                cv2.putText(
                    annotated_frame,
                    f"Lower overlap ({self.prev_camera[camera_id]}-{camera_id})",
                    (overlap_polygon[0][0] + 10, overlap_polygon[0][1] + 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),  # Yellow text
                    2
                )
        except Exception as e:
            print(f"Error drawing regions: {str(e)}")
            traceback.print_exc()  # Print detailed error
        
        # Draw trajectories
        try:
            annotated_frame = self.annotators[camera_id]['trace'].annotate(
                scene=annotated_frame, 
                detections=detections
            )
        except Exception as e:
            print(f"Error drawing trajectories: {str(e)}")
        
        # Draw detection boxes and labels
        try:
            # Use colored annotation for detection boxes
            if hasattr(detections, '__iter__'):
                for i, d in enumerate(detections):
                    try:
                        if i < len(colors):
                            color = colors[i]
                        else:
                            color = sv.Color.GREEN
                        
                        # Get coordinates using multiple methods
                        coords = None
                        
                        # Method 1: Try accessing xyxy attribute
                        if hasattr(d, 'xyxy') and hasattr(d.xyxy, '__iter__') and len(d.xyxy) > 0:
                            # Ensure it's a list of numbers not a nested list
                            try:
                                if hasattr(d.xyxy[0], '__iter__') and len(d.xyxy[0]) >= 4:
                                    # Handle nested array [[x1, y1, x2, y2]]
                                    coords = [float(v) for v in d.xyxy[0][:4]]
                                else:
                                    # Handle flat array [x1, y1, x2, y2]
                                    coords = [float(v) for v in d.xyxy[:4]]
                            except (TypeError, IndexError) as e:
                                print(f"Error processing xyxy coordinates: {e}, type: {type(d.xyxy)}")
                                
                        # Method 2: If d is a tuple, use coordinates directly from tuple
                        elif isinstance(d, tuple) and len(d) >= 4:
                            try:
                                coords = [float(v) for v in d[:4]]
                            except (TypeError, ValueError) as e:
                                print(f"Error processing tuple coordinates: {e}, type: {type(d)}")
                            
                        # Method 3: Try using bbox attribute
                        elif hasattr(d, 'bbox') and hasattr(d.bbox, '__iter__') and len(d.bbox) > 0:
                            try:
                                if hasattr(d.bbox[0], '__iter__') and len(d.bbox[0]) >= 4:
                                    # Handle nested array
                                    coords = [float(v) for v in d.bbox[0][:4]]
                                else:
                                    # Handle flat array
                                    coords = [float(v) for v in d.bbox[:4]]
                            except (TypeError, IndexError) as e:
                                print(f"Error processing bbox coordinates: {e}, type: {type(d.bbox)}")
                        
                        # If valid coordinates found, draw rectangle
                        if coords and len(coords) >= 4:
                            try:
                                x1, y1, x2, y2 = map(int, coords)
                                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color.as_bgr, 2)
                            except Exception as inner_e:
                                print(f"Error drawing rectangle: {inner_e}, coordinates: {coords}")
                        else:
                            print(f"Warning: Unable to get detection box coordinates, skipping drawing. Detection object type: {type(d)}")
                            
                    except Exception as e:
                        print(f"Error drawing single detection box: {str(e)}")
                        continue
                
                # Use label annotator to add labels
                try:
                    # Check if detections is a sv.Detections object
                    if isinstance(detections, sv.Detections):
                        annotated_frame = self.annotators[camera_id]['label'].annotate(
                            scene=annotated_frame, 
                            detections=detections, 
                            labels=labels
                        )
                    else:
                        # If not, manually add labels
                        for i, (tracker_id, point) in enumerate(zip(tracker_ids, points)):
                            if i < len(labels) and i < len(points):
                                label = labels[i]
                                x, y = point
                                # Add label above detection box
                                text_x = x - 10  # Center
                                text_y = y - 10  # Above box
                                text_color = colors[i].as_bgr if i < len(colors) else (0, 255, 0)
                                cv2.putText(
                                    annotated_frame,
                                    label,
                                    (text_x, text_y),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,  # Font size
                                    text_color,  # Font color
                                    1,  # Font thickness
                                    cv2.LINE_AA
                                )
                except Exception as e:
                    print(f"Error adding labels: {str(e)}")
                    # Manually add some basic info to the image, ensuring there's always some visible result
                    cv2.putText(
                        annotated_frame,
                        f"Detected {len(tracker_ids) if hasattr(tracker_ids, '__len__') else '?'} objects",
                        (50, 170),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )
        except Exception as e:
            print(f"Error drawing all detection boxes and labels: {str(e)}")
            traceback.print_exc()  # Print detailed error stack
            
        # Add camera ID and statistics to frame
        annotated_frame = sv.draw_text(
            scene=annotated_frame,
            text=f"Camera {camera_id}",
            text_anchor=sv.Point(x=50, y=50),
            text_scale=1.0,
            text_thickness=2,
            text_padding=3,
            text_color=sv.Color.GREEN
        )
        
        # Add information about vehicles in overlap areas
        if camera_id == "UAV1":
            # 上部分区域（Upper overlap area）
            if "UAV1_upper" in self.overlap_entry_times and self.overlap_entry_times["UAV1_upper"]:
                vehicles_in_overlap = len(self.overlap_entry_times["UAV1_upper"])
                annotated_frame = sv.draw_text(
                    scene=annotated_frame,
                    text=f"Vehicles in UAV1 upper (right to left): {vehicles_in_overlap}",
                    text_anchor=sv.Point(x=50, y=200),
                    text_scale=0.7,
                    text_thickness=2,
                    text_padding=3,
                    text_color=sv.Color.YELLOW
                )
                
                # Show vehicle IDs in overlap area
                if vehicles_in_overlap > 0:
                    overlap_ids = list(self.overlap_entry_times["UAV1_upper"].keys())[:5]  # Show max 5
                    overlap_text = f"IDs: {', '.join(map(str, overlap_ids))}"
                    if len(overlap_ids) > 5:
                        overlap_text += f"... +{len(overlap_ids)-5}"
                        
                    annotated_frame = sv.draw_text(
                        scene=annotated_frame,
                        text=overlap_text,
                        text_anchor=sv.Point(x=50, y=230),
                        text_scale=0.6,
                        text_thickness=1,
                        text_padding=3,
                        text_color=sv.Color.YELLOW
                    )
            
            # 下部分区域（Lower overlap area）
            if "UAV1_lower" in self.overlap_entry_times and self.overlap_entry_times["UAV1_lower"]:
                vehicles_in_overlap = len(self.overlap_entry_times["UAV1_lower"])
                annotated_frame = sv.draw_text(
                    scene=annotated_frame,
                    text=f"Vehicles in UAV1 lower (left to right): {vehicles_in_overlap}",
                    text_anchor=sv.Point(x=50, y=260),
                    text_scale=0.7,
                    text_thickness=2,
                    text_padding=3,
                    text_color=sv.Color.YELLOW
                )
                
                # Show vehicle IDs in overlap area
                if vehicles_in_overlap > 0:
                    overlap_ids = list(self.overlap_entry_times["UAV1_lower"].keys())[:5]  # Show max 5
                    overlap_text = f"IDs: {', '.join(map(str, overlap_ids))}"
                    if len(overlap_ids) > 5:
                        overlap_text += f"... +{len(overlap_ids)-5}"
                        
                    annotated_frame = sv.draw_text(
                        scene=annotated_frame,
                        text=overlap_text,
                        text_anchor=sv.Point(x=50, y=290),
                        text_scale=0.6,
                        text_thickness=1,
                        text_padding=3,
                        text_color=sv.Color.YELLOW
                    )
        
        elif camera_id == "UAV2":
            # 左侧上部分区域（Left upper overlap area）
            if "UAV2_left_upper" in self.overlap_entry_times and self.overlap_entry_times["UAV2_left_upper"]:
                vehicles_in_left = len(self.overlap_entry_times["UAV2_left_upper"])
                annotated_frame = sv.draw_text(
                    scene=annotated_frame,
                    text=f"UAV2 left upper (right to left): {vehicles_in_left}",
                    text_anchor=sv.Point(x=50, y=200),
                    text_scale=0.7,
                    text_thickness=2,
                    text_padding=3,
                    text_color=sv.Color.YELLOW
                )
                
                if vehicles_in_left > 0:
                    overlap_ids = list(self.overlap_entry_times["UAV2_left_upper"].keys())[:5]
                    overlap_text = f"IDs: {', '.join(map(str, overlap_ids))}"
                    if len(overlap_ids) > 5:
                        overlap_text += f"... +{len(overlap_ids)-5}"
                    annotated_frame = sv.draw_text(
                        scene=annotated_frame,
                        text=overlap_text,
                        text_anchor=sv.Point(x=50, y=230),
                        text_scale=0.6,
                        text_thickness=1,
                        text_padding=3,
                        text_color=sv.Color.YELLOW
                    )
            
            # 左侧下部分区域（Left lower overlap area）
            if "UAV2_left_lower" in self.overlap_entry_times and self.overlap_entry_times["UAV2_left_lower"]:
                vehicles_in_left = len(self.overlap_entry_times["UAV2_left_lower"])
                annotated_frame = sv.draw_text(
                    scene=annotated_frame,
                    text=f"UAV2 left lower (left to right): {vehicles_in_left}",
                    text_anchor=sv.Point(x=50, y=260),
                    text_scale=0.7,
                    text_thickness=2,
                    text_padding=3,
                    text_color=sv.Color.YELLOW
                )
                
                if vehicles_in_left > 0:
                    overlap_ids = list(self.overlap_entry_times["UAV2_left_lower"].keys())[:5]
                    overlap_text = f"IDs: {', '.join(map(str, overlap_ids))}"
                    if len(overlap_ids) > 5:
                        overlap_text += f"... +{len(overlap_ids)-5}"
                    annotated_frame = sv.draw_text(
                        scene=annotated_frame,
                        text=overlap_text,
                        text_anchor=sv.Point(x=50, y=290),
                        text_scale=0.6,
                        text_thickness=1,
                        text_padding=3,
                        text_color=sv.Color.YELLOW
                    )
            
            # 右侧上部分区域（Right upper overlap area）
            if "UAV2_right_upper" in self.overlap_entry_times and self.overlap_entry_times["UAV2_right_upper"]:
                vehicles_in_right = len(self.overlap_entry_times["UAV2_right_upper"])
                annotated_frame = sv.draw_text(
                    scene=annotated_frame,
                    text=f"UAV2 right upper (right to left): {vehicles_in_right}",
                    text_anchor=sv.Point(x=50, y=320),
                    text_scale=0.7,
                    text_thickness=2,
                    text_padding=3,
                    text_color=sv.Color.YELLOW
                )
                
                if vehicles_in_right > 0:
                    overlap_ids = list(self.overlap_entry_times["UAV2_right_upper"].keys())[:5]
                    overlap_text = f"IDs: {', '.join(map(str, overlap_ids))}"
                    if len(overlap_ids) > 5:
                        overlap_text += f"... +{len(overlap_ids)-5}"
                    annotated_frame = sv.draw_text(
                        scene=annotated_frame,
                        text=overlap_text,
                        text_anchor=sv.Point(x=50, y=350),
                        text_scale=0.6,
                        text_thickness=1,
                        text_padding=3,
                        text_color=sv.Color.YELLOW
                    )
            
            # 右侧下部分区域（Right lower overlap area）
            if "UAV2_right_lower" in self.overlap_entry_times and self.overlap_entry_times["UAV2_right_lower"]:
                vehicles_in_right = len(self.overlap_entry_times["UAV2_right_lower"])
                annotated_frame = sv.draw_text(
                    scene=annotated_frame,
                    text=f"UAV2 right lower (left to right): {vehicles_in_right}",
                    text_anchor=sv.Point(x=50, y=380),
                    text_scale=0.7,
                    text_thickness=2,
                    text_padding=3,
                    text_color=sv.Color.YELLOW
                )
                
                if vehicles_in_right > 0:
                    overlap_ids = list(self.overlap_entry_times["UAV2_right_lower"].keys())[:5]
                    overlap_text = f"IDs: {', '.join(map(str, overlap_ids))}"
                    if len(overlap_ids) > 5:
                        overlap_text += f"... +{len(overlap_ids)-5}"
                    annotated_frame = sv.draw_text(
                        scene=annotated_frame,
                        text=overlap_text,
                        text_anchor=sv.Point(x=50, y=410),
                        text_scale=0.6,
                        text_thickness=1,
                        text_padding=3,
                        text_color=sv.Color.YELLOW
                    )
        
        elif camera_id == "UAV3":
            # 上部分区域（Upper overlap area）
            if "UAV3_upper" in self.overlap_entry_times and self.overlap_entry_times["UAV3_upper"]:
                vehicles_in_overlap = len(self.overlap_entry_times["UAV3_upper"])
                annotated_frame = sv.draw_text(
                    scene=annotated_frame,
                    text=f"Vehicles in UAV3 upper (right to left): {vehicles_in_overlap}",
                    text_anchor=sv.Point(x=50, y=200),
                    text_scale=0.7,
                    text_thickness=2,
                    text_padding=3,
                    text_color=sv.Color.YELLOW
                )
                
                if vehicles_in_overlap > 0:
                    overlap_ids = list(self.overlap_entry_times["UAV3_upper"].keys())[:5]
                    overlap_text = f"IDs: {', '.join(map(str, overlap_ids))}"
                    if len(overlap_ids) > 5:
                        overlap_text += f"... +{len(overlap_ids)-5}"
                    annotated_frame = sv.draw_text(
                        scene=annotated_frame,
                        text=overlap_text,
                        text_anchor=sv.Point(x=50, y=230),
                        text_scale=0.6,
                        text_thickness=1,
                        text_padding=3,
                        text_color=sv.Color.YELLOW
                    )
            
            # 下部分区域（Lower overlap area）
            if "UAV3_lower" in self.overlap_entry_times and self.overlap_entry_times["UAV3_lower"]:
                vehicles_in_overlap = len(self.overlap_entry_times["UAV3_lower"])
                annotated_frame = sv.draw_text(
                    scene=annotated_frame,
                    text=f"Vehicles in UAV3 lower (left to right): {vehicles_in_overlap}",
                    text_anchor=sv.Point(x=50, y=260),
                    text_scale=0.7,
                    text_thickness=2,
                    text_padding=3,
                    text_color=sv.Color.YELLOW
                )
                
                if vehicles_in_overlap > 0:
                    overlap_ids = list(self.overlap_entry_times["UAV3_lower"].keys())[:5]
                    overlap_text = f"IDs: {', '.join(map(str, overlap_ids))}"
                    if len(overlap_ids) > 5:
                        overlap_text += f"... +{len(overlap_ids)-5}"
                    annotated_frame = sv.draw_text(
                        scene=annotated_frame,
                        text=overlap_text,
                        text_anchor=sv.Point(x=50, y=290),
                        text_scale=0.6,
                        text_thickness=1,
                        text_padding=3,
                        text_color=sv.Color.YELLOW
                    )
        
        # Add waiting vehicle information
        if camera_id in self.waiting_vehicles and self.waiting_vehicles[camera_id]:
            wait_info = f"Waiting for match: {len(self.waiting_vehicles[camera_id])}"
            annotated_frame = sv.draw_text(
                scene=annotated_frame,
                text=wait_info,
                text_anchor=sv.Point(x=50, y=80),
                text_scale=0.7,
                text_thickness=2,
                text_padding=3,
                text_color=sv.Color.YELLOW
            )
            
            # Show waiting vehicle IDs and sources
            waiting_info = []
            for w in self.waiting_vehicles[camera_id][:5]:  # Show max 5
                vehicle_id = w[0]
                prev_cam = self.prev_camera.get(camera_id, "?")
                waiting_info.append(f"{vehicle_id}({prev_cam})")
            
            ids_text = f"Waiting: {', '.join(waiting_info)}"
            if len(self.waiting_vehicles[camera_id]) > 5:
                ids_text += f"... +{len(self.waiting_vehicles[camera_id])-5}"
                
            annotated_frame = sv.draw_text(
                scene=annotated_frame,
                text=ids_text,
                text_anchor=sv.Point(x=50, y=110),
                text_scale=0.6,
                text_thickness=1,
                text_padding=3,
                text_color=sv.Color.YELLOW
            )
        
        # Add cross-camera tracking statistics
        cross_camera_count = 0
        cross_camera_ids = []
        for global_id in self.global_id_mapping.values():
            if len(self.vehicle_status.get(global_id, {})) > 1:
                cross_camera_count += 1
                cameras = '+'.join(sorted(self.vehicle_status.get(global_id, {}).keys()))
                cross_camera_ids.append((global_id, cameras))
        
        annotated_frame = sv.draw_text(
            scene=annotated_frame,
            text=f"Cross-camera tracking: {cross_camera_count}",
            text_anchor=sv.Point(x=50, y=140),
            text_scale=0.7,
            text_thickness=2,
            text_padding=3,
            text_color=sv.Color.YELLOW
        )
        
        # Show cross-camera tracked vehicle IDs and cameras
        if cross_camera_count > 0:
            cross_info = []
            for global_id, cameras in cross_camera_ids[:3]:  # Show max 3
                cross_info.append(f"{global_id}({cameras})")
            
            cross_text = f"Cross-camera IDs: {', '.join(cross_info)}"
            if len(cross_camera_ids) > 3:
                cross_text += f"... +{len(cross_camera_ids)-3}"
                
            annotated_frame = sv.draw_text(
                scene=annotated_frame,
                text=cross_text,
                text_anchor=sv.Point(x=50, y=170),
                text_scale=0.6,
                text_thickness=1,
                text_padding=3,
                text_color=sv.Color.YELLOW
            )
            
        # Add frame number
        annotated_frame = sv.draw_text(
            scene=annotated_frame,
            text=f"Frame: {frame_index}",
            text_anchor=sv.Point(x=annotated_frame.shape[1] - 150, y=50),
            text_scale=0.7,
            text_thickness=2,
            text_padding=3,
            text_color=sv.Color.WHITE
        )
        
        # Add timecode
        fps = self.camera_info[camera_id]['video_info'].fps
        seconds = frame_index / fps
        minutes = int(seconds / 60)
        seconds = seconds % 60
        timecode = f"{minutes:02d}:{seconds:05.2f}"
        annotated_frame = sv.draw_text(
            scene=annotated_frame,
            text=timecode,
            text_anchor=sv.Point(x=annotated_frame.shape[1] - 150, y=90),
            text_scale=0.7,
            text_thickness=2,
            text_padding=3,
            text_color=sv.Color.WHITE
        )
        
        # Write frame to video
        self.video_sinks[camera_id].write_frame(annotated_frame)
        
        return annotated_frame, detections
        
    except Exception as e:
        print(f"Error processing frame: {str(e)}")
        # Return original frame and empty detections in case of error
        empty_frame = frame.copy()
        cv2.putText(
            empty_frame,
            f"Processing error: {str(e)}",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )
        return empty_frame, sv.Detections.empty()

def process_camera_thread(self, camera_id, shared_frames_dict, frame_index):
    """Process frames for a single camera in a dedicated thread"""
    try:
        frame = next(self.frame_generators[camera_id])
        
        # Process the frame
        annotated_frame, detections = self.process_frame(
            camera_id, frame, frame_index
        )
        
        # Store the frame and detections in the shared dictionary
        with self.frame_lock:
            shared_frames_dict[camera_id] = {
                'frame': frame,
                'annotated_frame': annotated_frame,
                'detections': detections
            }
            
        return True
    except StopIteration:
        with self.frame_lock:
            shared_frames_dict[camera_id] = None
        return False

def visualize_frames(self, shared_frames_dict):
    """Visualize frames from all cameras"""
    # Create windows for each camera
    window_width = 640
    window_height = 420
    gap = 0  # Gap between windows
    
    for i, camera_id in enumerate(self.camera_info):
        window_name = f"Camera {camera_id}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        # Set a larger window size
        cv2.resizeWindow(window_name, window_width, window_height)
        # Position window horizontally
        x_pos = i * (window_width + gap)
        cv2.moveWindow(window_name, x_pos, 0)
    
    # Display frames from all cameras
    for camera_id, data in shared_frames_dict.items():
        if data is not None:
            frame = data['annotated_frame']
            cv2.imshow(f"Camera {camera_id}", frame)
    
    # Wait for a short time to allow the display to update
    cv2.waitKey(1)

def _initialize_camera_ids(self, camera_id, frame):
    """Initialize vehicle IDs for camera"""
    print(f"Processing first frame of {camera_id} to initialize IDs...")
    
    # Get camera-specific information
    video_info = self.camera_info[camera_id]['video_info']
    
    # Run detection and tracking
    result = self.model(frame)[0]
    detections = sv.Detections.from_ultralytics(result)
    detections = detections[detections.confidence > self.confidence_threshold]
    detections = detections.with_nms(threshold=self.iou_threshold)
    detections = self.trackers[camera_id].update_with_detections(detections=detections)
    
    # Get anchor points
    points = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
    points = points.astype(int)
    
    print(f"Found {len(detections)} vehicles in the first frame of {camera_id}")
    
    # Initialize ID for each detection
    for i, (tracker_id, [x, y]) in enumerate(zip(detections.tracker_id, points)):
        camera_tracker_id = f"{camera_id}_{tracker_id}"
        
        # Skip trackers that already have global IDs
        if camera_tracker_id in self.global_id_mapping:
            continue
        
        # Assign new global ID
        with self.global_id_lock:
            global_id = self.next_global_id
            self.next_global_id += 1
            self.global_id_mapping[camera_tracker_id] = global_id
            
            # Initialize tracking data structures
            self.coordinates[camera_id][tracker_id] = [(x, y)]
            self.last_known_positions[global_id] = (x, y)
            
            # Initialize vehicle status
            self.vehicle_status[global_id][camera_id] = "active"
            
            # Initially speed and direction are unknown
            metadata = {
                'speed': 0,
                'direction': "unknown",
                'position': (x, y),
                'last_seen': time.time()
            }
            
            # Save metadata
            self.vehicle_metadata[global_id] = metadata
            
            print(f"Assigned ID {global_id} to vehicle {tracker_id} in {camera_id}")

def _cleanup_waiting_vehicles(self, current_time):
    """Clean up timed-out waiting vehicles"""
    for camera_id in self.waiting_vehicles:
        # Remove timed-out vehicles
        self.waiting_vehicles[camera_id] = [
            item for item in self.waiting_vehicles[camera_id]
            if (current_time - item[1]) <= self.match_timeout
        ]

def process_videos(self):
    """First process each camera's first frame to assign IDs, then process all frames simultaneously for tracking"""
    print("Starting sequential initialization to assign IDs...")
    
    # First, process the first frame of each camera
    for camera_id in self.camera_order:
        print(f"Initializing camera {camera_id} to assign IDs...")
        
        # Get the first frame for the camera
        frame_generator = self.frame_generators[camera_id]
        try:
            frame = next(frame_generator)
            
            # Process first frame to assign IDs
            self._initialize_camera_ids(camera_id, frame)
            
            # Mark camera as initialized
            self.camera_initialized[camera_id] = True
            
            # Reset frame generator for regular processing
            self.frame_generators[camera_id] = sv.get_video_frames_generator(
                source_path=self.camera_info[camera_id]['source_path']
            )
            
            print(f"Completed initialization of camera {camera_id}")
        except StopIteration:
            print(f"Warning: Camera {camera_id} has no frames")
    
    print("ID assignment completed. Starting multi-camera tracking...")
    
    # Now process all frames from all cameras simultaneously
    frame_index = 0
    last_cleanup_time = time.time()
    last_used_ids_cleanup_time = time.time()  # 添加对used_ids的清理时间跟踪
    
    # Use ThreadPoolExecutor for parallel processing
    with contextlib.ExitStack() as stack:
        # Register all CSV and video sinks with the context manager
        for camera_id in self.csv_sinks:
            stack.enter_context(self.csv_sinks[camera_id])
            stack.enter_context(self.video_sinks[camera_id])
        
        # Process frames until all cameras are done
        with ThreadPoolExecutor(max_workers=len(self.camera_info)) as executor:
            while True:
                shared_frames_dict = {}
                futures = {}
                
                # Process frames from each camera in parallel
                for camera_id in self.camera_info:
                    futures[camera_id] = executor.submit(
                        self.process_camera_thread, 
                        camera_id, 
                        shared_frames_dict, 
                        frame_index
                    )
                
                # Wait for all cameras to finish processing
                for camera_id, future in futures.items():
                    future.result()
                
                # Periodically clean up waiting vehicles list
                current_time = time.time()
                if current_time - last_cleanup_time > 2.0:  # Clean up every 2 seconds
                    self._cleanup_waiting_vehicles(current_time)
                    last_cleanup_time = current_time
                
                # 定期清理已使用的ID集合
                if current_time - last_used_ids_cleanup_time > 10.0:  # 每10秒清理一次
                    if hasattr(self, '_cleanup_used_ids'):
                        self._cleanup_used_ids()
                        last_used_ids_cleanup_time = current_time
                        
                        # 打印当前等待队列和已使用ID状态，用于调试
                        if hasattr(self, 'waiting_queues') and hasattr(self, 'used_ids'):
                            print("\n=== Queue and Used IDs Status ===")
                            # 上部分车道（从右到左）
                            print("--- Upper Lanes (Right to Left) ---")
                            print(f"UAV1 to UAV2 upper queue: {self.waiting_queues.get('UAV1_to_UAV2_upper', [])}")
                            print(f"UAV2 to UAV1 upper queue: {self.waiting_queues.get('UAV2_to_UAV1_upper', [])}")
                            print(f"UAV2 to UAV3 upper queue: {self.waiting_queues.get('UAV2_to_UAV3_upper', [])}")
                            print(f"UAV3 to UAV2 upper queue: {self.waiting_queues.get('UAV3_to_UAV2_upper', [])}")
                            
                            # 下部分车道（从左到右）
                            print("\n--- Lower Lanes (Left to Right) ---")
                            print(f"UAV1 to UAV2 lower queue: {self.waiting_queues.get('UAV1_to_UAV2_lower', [])}")
                            print(f"UAV2 to UAV1 lower queue: {self.waiting_queues.get('UAV2_to_UAV1_lower', [])}")
                            print(f"UAV2 to UAV3 lower queue: {self.waiting_queues.get('UAV2_to_UAV3_lower', [])}")
                            print(f"UAV3 to UAV2 lower queue: {self.waiting_queues.get('UAV3_to_UAV2_lower', [])}")
                            
                            # 上部分车道已使用ID
                            print("\n--- Upper Lanes Used IDs ---")
                            print(f"UAV1 to UAV2 upper used: {self.used_ids.get('UAV1_to_UAV2_upper', set())}")
                            print(f"UAV2 to UAV1 upper used: {self.used_ids.get('UAV2_to_UAV1_upper', set())}")
                            print(f"UAV2 to UAV3 upper used: {self.used_ids.get('UAV2_to_UAV3_upper', set())}")
                            print(f"UAV3 to UAV2 upper used: {self.used_ids.get('UAV3_to_UAV2_upper', set())}")
                            
                            # 下部分车道已使用ID
                            print("\n--- Lower Lanes Used IDs ---")
                            print(f"UAV1 to UAV2 lower used: {self.used_ids.get('UAV1_to_UAV2_lower', set())}")
                            print(f"UAV2 to UAV1 lower used: {self.used_ids.get('UAV2_to_UAV1_lower', set())}")
                            print(f"UAV2 to UAV3 lower used: {self.used_ids.get('UAV2_to_UAV3_lower', set())}")
                            print(f"UAV3 to UAV2 lower used: {self.used_ids.get('UAV3_to_UAV2_lower', set())}")
                            print("=============================\n")
                
                # Check if all cameras are done
                with self.frame_lock:
                    all_done = all(data is None for data in shared_frames_dict.values())
                    if all_done:
                        break
                    
                    # Visualize frames
                    self.visualize_frames(shared_frames_dict)
                
                frame_index += 1
                
                # Print progress every 100 frames
                if frame_index % 100 == 0:
                    print(f"Processed {frame_index} frames")
                    
                    # Print current active vehicle status
                    active_vehicles = set()
                    for global_id, status in self.vehicle_status.items():
                        if any(s == "active" for s in status.values()):
                            active_vehicles.add(global_id)
                    
                    print(f"Currently active vehicles: {len(active_vehicles)}")
                    for global_id in active_vehicles:
                        camera_info = ", ".join([f"{cam}: {state}" for cam, state in self.vehicle_status[global_id].items()])
                        print(f"  Vehicle {global_id}: {camera_info}")
    
    # Cleanup
    cv2.destroyAllWindows()
    print(f"Completed processing {frame_index} frames")
    
    # Print final vehicle tracking statistics
    print("\n===== Vehicle Tracking Statistics =====")
    print(f"Total vehicles: {len(self.vehicle_metadata)}")
    
    # Count vehicles for each camera
    camera_vehicle_counts = defaultdict(int)
    for global_id, status in self.vehicle_status.items():
        for camera_id in status:
            camera_vehicle_counts[camera_id] += 1
    
    for camera_id, count in camera_vehicle_counts.items():
        print(f"{camera_id}: {count} vehicles")
    
    # Count successfully cross-camera tracked vehicles
    cross_camera_vehicles = []
    for global_id, status in self.vehicle_status.items():
        if len(status) > 1:
            cross_camera_vehicles.append(global_id)
    
    print(f"Successfully cross-camera tracked vehicles: {len(cross_camera_vehicles)}")
    for global_id in cross_camera_vehicles:
        camera_info = ", ".join([f"{cam}" for cam in self.vehicle_status[global_id].keys()])
        print(f"  Vehicle {global_id}: {camera_info}") 