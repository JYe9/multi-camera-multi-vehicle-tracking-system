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
    
    # 确定车辆在上部分还是下部分
    middle_y = 1225  # 与MultiCameraTracker初始化中的middle_y保持一致
    is_upper = y < middle_y
    
    # 检查车辆在哪个重叠区域
    if camera_id == "UAV1":
        # 上部分（从右到左方向）
        if is_upper and self._is_in_region(position, camera_id, "overlap_next_upper"):
            key = "UAV1_upper"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV1 upper overlap area (right to left)")
                
                # 添加到UAV2的上部分等待列表（从右到左方向）
                if "UAV2" in self.camera_info:
                    # 获取当前车辆元数据
                    metadata = self.vehicle_metadata.get(global_id, {})
                    
                    # 添加到UAV2的等待列表
                    self.waiting_vehicles["UAV2"].append((
                        global_id, 
                        current_time, 
                        position, 
                        metadata
                    ))
                    print(f"Vehicle {global_id} in UAV1 upper overlap area, added to UAV2's waiting match list (right to left)")
        
        # 下部分（从左到右方向）
        elif not is_upper and self._is_in_region(position, camera_id, "overlap_next_lower"):
            key = "UAV1_lower"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV1 lower overlap area (left to right)")
                
                # 添加到UAV2的下部分等待列表（从左到右方向）
                if "UAV2" in self.camera_info:
                    metadata = self.vehicle_metadata.get(global_id, {})
                    self.waiting_vehicles["UAV2"].append((
                        global_id, 
                        current_time, 
                        position, 
                        metadata
                    ))
                    print(f"Vehicle {global_id} in UAV1 lower overlap area, added to UAV2's waiting match list (left to right)")
    
    elif camera_id == "UAV2":
        # 检查左侧上部分重叠区域（从右到左方向）
        if is_upper and self._is_in_region(position, camera_id, "overlap_prev_upper"):
            key = "UAV2_left_upper"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV2 left upper overlap area (right to left)")
                
                # 添加到UAV1的上部分等待列表（从右到左方向）
                metadata = self.vehicle_metadata.get(global_id, {})
                self.waiting_vehicles["UAV1"].append((
                    global_id,
                    current_time,
                    position,
                    metadata
                ))
                print(f"Vehicle {global_id} in UAV2 left upper overlap area, added to UAV1's waiting match list (right to left)")
        
        # 检查左侧下部分重叠区域（从左到右方向）
        elif not is_upper and self._is_in_region(position, camera_id, "overlap_prev_lower"):
            key = "UAV2_left_lower"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV2 left lower overlap area (left to right)")
                
                # 添加到UAV1的下部分等待列表（从左到右方向）
                metadata = self.vehicle_metadata.get(global_id, {})
                self.waiting_vehicles["UAV1"].append((
                    global_id,
                    current_time,
                    position,
                    metadata
                ))
                print(f"Vehicle {global_id} in UAV2 left lower overlap area, added to UAV1's waiting match list (left to right)")
        
        # 检查右侧上部分重叠区域（从右到左方向）
        elif is_upper and self._is_in_region(position, camera_id, "overlap_next_upper"):
            key = "UAV2_right_upper"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV2 right upper overlap area (right to left)")
                
                # 添加到UAV3的上部分等待列表（从右到左方向）
                if "UAV3" in self.camera_info:
                    metadata = self.vehicle_metadata.get(global_id, {})
                    self.waiting_vehicles["UAV3"].append((
                        global_id,
                        current_time,
                        position,
                        metadata
                    ))
                    print(f"Vehicle {global_id} in UAV2 right upper overlap area, added to UAV3's waiting match list (right to left)")
        
        # 检查右侧下部分重叠区域（从左到右方向）
        elif not is_upper and self._is_in_region(position, camera_id, "overlap_next_lower"):
            key = "UAV2_right_lower"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV2 right lower overlap area (left to right)")
                
                # 添加到UAV3的下部分等待列表（从左到右方向）
                if "UAV3" in self.camera_info:
                    metadata = self.vehicle_metadata.get(global_id, {})
                    self.waiting_vehicles["UAV3"].append((
                        global_id,
                        current_time,
                        position,
                        metadata
                    ))
                    print(f"Vehicle {global_id} in UAV2 right lower overlap area, added to UAV3's waiting match list (left to right)")
    
    elif camera_id == "UAV3":
        # 检查上部分重叠区域（从右到左方向）
        if is_upper and self._is_in_region(position, camera_id, "overlap_prev_upper"):
            key = "UAV3_upper"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV3 upper overlap area (right to left)")
                
                # 添加到UAV2的上部分等待列表（从右到左方向）
                metadata = self.vehicle_metadata.get(global_id, {})
                self.waiting_vehicles["UAV2"].append((
                    global_id,
                    current_time,
                    position,
                    metadata
                ))
                print(f"Vehicle {global_id} in UAV3 upper overlap area, added to UAV2's waiting match list (right to left)")
        
        # 检查下部分重叠区域（从左到右方向）
        elif not is_upper and self._is_in_region(position, camera_id, "overlap_prev_lower"):
            key = "UAV3_lower"
            if global_id not in self.overlap_entry_times.get(key, {}):
                self.overlap_entry_times[key][global_id] = current_time
                self.vehicles_in_overlap[global_id][camera_id] = current_time
                print(f"Vehicle {global_id} entered UAV3 lower overlap area (left to right)")
                
                # 添加到UAV2的下部分等待列表（从左到右方向）
                metadata = self.vehicle_metadata.get(global_id, {})
                self.waiting_vehicles["UAV2"].append((
                    global_id,
                    current_time,
                    position,
                    metadata
                ))
                print(f"Vehicle {global_id} in UAV3 lower overlap area, added to UAV2's waiting match list (left to right)")
 