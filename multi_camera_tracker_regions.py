import time
import numpy as np
import cv2

def _is_in_region(self, position, camera_id, region_name):
    """Check if position is within a specific region of the camera"""
    if camera_id in self.camera_regions and region_name in self.camera_regions[camera_id]:
        region = self.camera_regions[camera_id][region_name]
        # Convert position to NumPy array
        point = np.array(position, dtype=np.float32)
        # Convert region to NumPy array
        region_array = np.array(region, dtype=np.float32)
        # Use OpenCV to detect if point is in polygon
        return cv2.pointPolygonTest(region_array, (point[0], point[1]), False) >= 0
    return False

def _update_region_tracking(self, camera_id, global_id, position, current_time):
    """Simplified region tracking, focusing only on overlap areas"""
    x, y = position
    
    # Determine whether the vehicle is in the upper or lower lane
    middle_y = 1225  # Keep consistent with the value defined in MultiCameraTracker
    is_upper = y < middle_y
    
    # Check which overlap region the vehicle belongs to
    if camera_id == "UAV1":
        # Upper lane (right-to-left)
        if is_upper and self._is_in_region(position, camera_id, "overlap_next_upper"):
            key = "UAV1_upper"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV1 upper overlap area (right to left)")
                
                # Add to UAV2 upper-lane candidate list (right-to-left flow)
                if "UAV2" in self.camera_info:
                    # Read current vehicle metadata
                    metadata = self.vehicle_metadata.get(global_id, {})
                    
                    # Append candidate to UAV2 waiting list
                    self.waiting_vehicles["UAV2"].append((
                        global_id,
                        time.time(),
                        position,
                        metadata,
                        "UAV1",
                        "upper",
                    ))
                    print(f"Vehicle {global_id} in UAV1 upper overlap area, added to UAV2's waiting match list (right to left)")
        
        # Lower lane (left-to-right)
        elif not is_upper and self._is_in_region(position, camera_id, "overlap_next_lower"):
            key = "UAV1_lower"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV1 lower overlap area (left to right)")
                
                # Add to UAV2 lower-lane candidate list (left-to-right flow)
                if "UAV2" in self.camera_info:
                    metadata = self.vehicle_metadata.get(global_id, {})
                    self.waiting_vehicles["UAV2"].append((
                        global_id,
                        time.time(),
                        position,
                        metadata,
                        "UAV1",
                        "lower",
                    ))
                    print(f"Vehicle {global_id} in UAV1 lower overlap area, added to UAV2's waiting match list (left to right)")
    
    elif camera_id == "UAV2":
        # Check left upper overlap region (right-to-left)
        if is_upper and self._is_in_region(position, camera_id, "overlap_prev_upper"):
            key = "UAV2_left_upper"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV2 left upper overlap area (right to left)")
                
                # Add to UAV1 upper-lane candidate list (right-to-left flow)
                metadata = self.vehicle_metadata.get(global_id, {})
                self.waiting_vehicles["UAV1"].append((
                    global_id,
                    time.time(),
                    position,
                    metadata,
                    "UAV2",
                    "upper",
                ))
                print(f"Vehicle {global_id} in UAV2 left upper overlap area, added to UAV1's waiting match list (right to left)")
        
        # Check left lower overlap region (left-to-right)
        elif not is_upper and self._is_in_region(position, camera_id, "overlap_prev_lower"):
            key = "UAV2_left_lower"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV2 left lower overlap area (left to right)")
                
                # Add to UAV1 lower-lane candidate list (left-to-right flow)
                metadata = self.vehicle_metadata.get(global_id, {})
                self.waiting_vehicles["UAV1"].append((
                    global_id,
                    time.time(),
                    position,
                    metadata,
                    "UAV2",
                    "lower",
                ))
                print(f"Vehicle {global_id} in UAV2 left lower overlap area, added to UAV1's waiting match list (left to right)")
        
        # Check right upper overlap region (right-to-left)
        elif is_upper and self._is_in_region(position, camera_id, "overlap_next_upper"):
            key = "UAV2_right_upper"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV2 right upper overlap area (right to left)")
                
                # Add to UAV3 upper-lane candidate list (right-to-left flow)
                if "UAV3" in self.camera_info:
                    metadata = self.vehicle_metadata.get(global_id, {})
                    self.waiting_vehicles["UAV3"].append((
                        global_id,
                        time.time(),
                        position,
                        metadata,
                        "UAV2",
                        "upper",
                    ))
                    print(f"Vehicle {global_id} in UAV2 right upper overlap area, added to UAV3's waiting match list (right to left)")
        
        # Check right lower overlap region (left-to-right)
        elif not is_upper and self._is_in_region(position, camera_id, "overlap_next_lower"):
            key = "UAV2_right_lower"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV2 right lower overlap area (left to right)")
                
                # Add to UAV3 lower-lane candidate list (left-to-right flow)
                if "UAV3" in self.camera_info:
                    metadata = self.vehicle_metadata.get(global_id, {})
                    self.waiting_vehicles["UAV3"].append((
                        global_id,
                        time.time(),
                        position,
                        metadata,
                        "UAV2",
                        "lower",
                    ))
                    print(f"Vehicle {global_id} in UAV2 right lower overlap area, added to UAV3's waiting match list (left to right)")
    
    elif camera_id == "UAV3":
        # Check upper overlap region (right-to-left)
        if is_upper and self._is_in_region(position, camera_id, "overlap_prev_upper"):
            key = "UAV3_upper"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV3 upper overlap area (right to left)")
                
                # Add to UAV2 upper-lane candidate list (right-to-left flow)
                metadata = self.vehicle_metadata.get(global_id, {})
                self.waiting_vehicles["UAV2"].append((
                    global_id,
                    time.time(),
                    position,
                    metadata,
                    "UAV3",
                    "upper",
                ))
                print(f"Vehicle {global_id} in UAV3 upper overlap area, added to UAV2's waiting match list (right to left)")
        
        # Check lower overlap region (left-to-right)
        elif not is_upper and self._is_in_region(position, camera_id, "overlap_prev_lower"):
            key = "UAV3_lower"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV3 lower overlap area (left to right)")
                
                # Add to UAV2 lower-lane candidate list (left-to-right flow)
                metadata = self.vehicle_metadata.get(global_id, {})
                self.waiting_vehicles["UAV2"].append((
                    global_id,
                    time.time(),
                    position,
                    metadata,
                    "UAV3",
                    "lower",
                ))
                print(f"Vehicle {global_id} in UAV3 lower overlap area, added to UAV2's waiting match list (left to right)")

 