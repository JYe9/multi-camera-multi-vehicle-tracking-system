def _simple_cross_camera_matching(self, camera_id, global_id, is_in_overlap_region, current_time):
    """
    简单的跨相机ID匹配逻辑，基于先进先出原则
    
    当车辆进入重叠区域时，将其ID加入等待队列
    当新车辆出现在下一相机时，使用队列中的第一个ID
    """
    # 获取位置，确定上下车道
    position = self.vehicle_metadata[global_id]['position']
    x, y = position
    middle_y = 1225  # 与初始化中的middle_y保持一致
    
    # 对于UAV1，需要考虑区域已向下移动130像素
    if camera_id == "UAV1":
        middle_y_uav1 = middle_y + 130
        is_upper = y < middle_y_uav1
    elif camera_id == "UAV2":
        # UAV2左侧使用标准middle_y，右侧向下移动230像素
        is_in_left_side = x < (3840 / 2)  # 判断是在左半边还是右半边
        
        if is_in_left_side:
            is_upper = y < middle_y
        else:  # 右半边
            middle_y_uav2_right = middle_y + 230
            is_upper = y < middle_y_uav2_right
    elif camera_id == "UAV3":
        # UAV3区域已向上移动250像素
        middle_y_uav3 = middle_y - 250
        is_upper = y < middle_y_uav3
    else:
        is_upper = y < middle_y
    
    # 初始化等待队列和已使用ID集合（如果尚未存在）
    if not hasattr(self, 'waiting_queues'):
        self.waiting_queues = {
            # 上部分车道（从右到左方向）
            "UAV1_to_UAV2_upper": [],  # 从UAV1到UAV2的上部分车辆ID队列
            "UAV2_to_UAV1_upper": [],  # 从UAV2到UAV1的上部分车辆ID队列
            "UAV2_to_UAV3_upper": [],  # 从UAV2到UAV3的上部分车辆ID队列
            "UAV3_to_UAV2_upper": [],  # 从UAV3到UAV2的上部分车辆ID队列
            
            # 下部分车道（从左到右方向）
            "UAV1_to_UAV2_lower": [],  # 从UAV1到UAV2的下部分车辆ID队列
            "UAV2_to_UAV1_lower": [],  # 从UAV2到UAV1的下部分车辆ID队列
            "UAV2_to_UAV3_lower": [],  # 从UAV2到UAV3的下部分车辆ID队列
            "UAV3_to_UAV2_lower": []   # 从UAV3到UAV2的下部分车辆ID队列
        }
        
    # 初始化已分配ID的集合（如果不存在）
    if not hasattr(self, 'used_ids'):
        self.used_ids = {
            # 上部分车道
            "UAV1_to_UAV2_upper": set(),  # 已从UAV1分配到UAV2的上部分ID集合
            "UAV2_to_UAV1_upper": set(),  # 已从UAV2分配到UAV1的上部分ID集合
            "UAV2_to_UAV3_upper": set(),  # 已从UAV2分配到UAV3的上部分ID集合
            "UAV3_to_UAV2_upper": set(),  # 已从UAV3分配到UAV2的上部分ID集合
            
            # 下部分车道
            "UAV1_to_UAV2_lower": set(),  # 已从UAV1分配到UAV2的下部分ID集合
            "UAV2_to_UAV1_lower": set(),  # 已从UAV2分配到UAV1的下部分ID集合
            "UAV2_to_UAV3_lower": set(),  # 已从UAV2分配到UAV3的下部分ID集合
            "UAV3_to_UAV2_lower": set()   # 已从UAV3分配到UAV2的下部分ID集合
        }
    
    # 处理进入重叠区域的车辆
    if is_in_overlap_region:
        if camera_id == "UAV1":
            # 处理UAV1区域中的车辆
            
            # 上部分车道（从右到左）
            if is_upper and self._is_in_region(position, camera_id, "overlap_next_upper"):
                queue_key = "UAV1_to_UAV2_upper"
                if (global_id not in self.waiting_queues[queue_key] and 
                    global_id not in self.used_ids[queue_key]):
                    self.waiting_queues[queue_key].append(global_id)
                    print(f"Vehicle {global_id} in UAV1 upper overlap area, added to UAV2 upper waiting queue (right to left)")
            
            # 下部分车道（从左到右）
            elif not is_upper and self._is_in_region(position, camera_id, "overlap_next_lower"):
                queue_key = "UAV1_to_UAV2_lower"
                if (global_id not in self.waiting_queues[queue_key] and 
                    global_id not in self.used_ids[queue_key]):
                    self.waiting_queues[queue_key].append(global_id)
                    print(f"Vehicle {global_id} in UAV1 lower overlap area, added to UAV2 lower waiting queue (left to right)")
        
        elif camera_id == "UAV2":
            # 处理UAV2区域中的车辆
            is_in_left_side = x < (3840 / 2)  # 判断是在左半边还是右半边
            
            if is_in_left_side:
                # 左侧上部分重叠区域（从右到左）
                if is_upper and self._is_in_region(position, camera_id, "overlap_prev_upper"):
                    queue_key = "UAV2_to_UAV1_upper"
                    if (global_id not in self.waiting_queues[queue_key] and 
                        global_id not in self.used_ids[queue_key]):
                        self.waiting_queues[queue_key].append(global_id)
                        print(f"Vehicle {global_id} in UAV2 left upper overlap area, added to UAV1 upper waiting queue (right to left)")
                
                # 左侧下部分重叠区域（从左到右）
                elif not is_upper and self._is_in_region(position, camera_id, "overlap_prev_lower"):
                    queue_key = "UAV2_to_UAV1_lower"
                    if (global_id not in self.waiting_queues[queue_key] and 
                        global_id not in self.used_ids[queue_key]):
                        self.waiting_queues[queue_key].append(global_id)
                        print(f"Vehicle {global_id} in UAV2 left lower overlap area, added to UAV1 lower waiting queue (left to right)")
            else:  # 右半边
                # 使用移动后的middle_y来判断上下车道
                middle_y_uav2_right = middle_y + 230
                is_upper_right = y < middle_y_uav2_right
                
                # 右侧上部分重叠区域（从右到左）
                if is_upper_right and self._is_in_region(position, camera_id, "overlap_next_upper"):
                    queue_key = "UAV2_to_UAV3_upper"
                    if (global_id not in self.waiting_queues[queue_key] and 
                        global_id not in self.used_ids[queue_key]):
                        self.waiting_queues[queue_key].append(global_id)
                        print(f"Vehicle {global_id} in UAV2 right upper overlap area, added to UAV3 upper waiting queue (right to left)")
                
                # 右侧下部分重叠区域（从左到右）
                elif not is_upper_right and self._is_in_region(position, camera_id, "overlap_next_lower"):
                    queue_key = "UAV2_to_UAV3_lower"
                    if (global_id not in self.waiting_queues[queue_key] and 
                        global_id not in self.used_ids[queue_key]):
                        self.waiting_queues[queue_key].append(global_id)
                        print(f"Vehicle {global_id} in UAV2 right lower overlap area, added to UAV3 lower waiting queue (left to right)")
        
        elif camera_id == "UAV3":
            # 处理UAV3区域中的车辆
            
            # 上部分重叠区域（从右到左）
            if is_upper and self._is_in_region(position, camera_id, "overlap_prev_upper"):
                queue_key = "UAV3_to_UAV2_upper"
                if (global_id not in self.waiting_queues[queue_key] and 
                    global_id not in self.used_ids[queue_key]):
                    self.waiting_queues[queue_key].append(global_id)
                    print(f"Vehicle {global_id} in UAV3 upper overlap area, added to UAV2 upper waiting queue (right to left)")
            
            # 下部分重叠区域（从左到右）
            elif not is_upper and self._is_in_region(position, camera_id, "overlap_prev_lower"):
                queue_key = "UAV3_to_UAV2_lower"
                if (global_id not in self.waiting_queues[queue_key] and 
                    global_id not in self.used_ids[queue_key]):
                    self.waiting_queues[queue_key].append(global_id)
                    print(f"Vehicle {global_id} in UAV3 lower overlap area, added to UAV2 lower waiting queue (left to right)")
    
    return None  # 默认返回None，表示不需要更改ID

def _assign_id_from_queue(self, camera_id, tracker_id):
    """
    为新出现的车辆分配来自等待队列的ID
    返回应使用的global_id，如果没有等待的ID则返回None
    """
    # 获取当前车辆的位置
    position = None
    for track_id, coords in self.coordinates[camera_id].items():
        if track_id == tracker_id and coords:
            position = coords[-1]
            break
    
    if position is None:
        return None
    
    # 确定上下车道
    x, y = position
    middle_y = 1225  # 与初始化中的middle_y保持一致
    
    # 对于UAV1，需要考虑区域已向下移动130像素
    if camera_id == "UAV1":
        middle_y_uav1 = middle_y + 130
        is_upper = y < middle_y_uav1
    elif camera_id == "UAV2":
        # UAV2左侧使用标准middle_y，右侧向下移动230像素
        is_in_left_side = x < (3840 / 2)  # 判断是在左半边还是右半边
        
        if is_in_left_side:
            is_upper = y < middle_y
        else:  # 右半边
            middle_y_uav2_right = middle_y + 230
            is_upper = y < middle_y_uav2_right
    elif camera_id == "UAV3":
        # UAV3区域已向上移动250像素
        middle_y_uav3 = middle_y - 250
        is_upper = y < middle_y_uav3
    else:
        is_upper = y < middle_y
    
    # 初始化等待队列（如果尚未存在）
    if not hasattr(self, 'waiting_queues'):
        self.waiting_queues = {
            # 上部分车道（从右到左方向）
            "UAV1_to_UAV2_upper": [],  # 从UAV1到UAV2的上部分车辆ID队列
            "UAV2_to_UAV1_upper": [],  # 从UAV2到UAV1的上部分车辆ID队列
            "UAV2_to_UAV3_upper": [],  # 从UAV2到UAV3的上部分车辆ID队列
            "UAV3_to_UAV2_upper": [],  # 从UAV3到UAV2的上部分车辆ID队列
            
            # 下部分车道（从左到右方向）
            "UAV1_to_UAV2_lower": [],  # 从UAV1到UAV2的下部分车辆ID队列
            "UAV2_to_UAV1_lower": [],  # 从UAV2到UAV1的下部分车辆ID队列
            "UAV2_to_UAV3_lower": [],  # 从UAV2到UAV3的下部分车辆ID队列
            "UAV3_to_UAV2_lower": []   # 从UAV3到UAV2的下部分车辆ID队列
        }
    
    # 初始化已分配ID的集合（如果不存在）
    if not hasattr(self, 'used_ids'):
        self.used_ids = {
            # 上部分车道
            "UAV1_to_UAV2_upper": set(),  # 已从UAV1分配到UAV2的上部分ID集合
            "UAV2_to_UAV1_upper": set(),  # 已从UAV2分配到UAV1的上部分ID集合
            "UAV2_to_UAV3_upper": set(),  # 已从UAV2分配到UAV3的上部分ID集合
            "UAV3_to_UAV2_upper": set(),  # 已从UAV3分配到UAV2的上部分ID集合
            
            # 下部分车道
            "UAV1_to_UAV2_lower": set(),  # 已从UAV1分配到UAV2的下部分ID集合
            "UAV2_to_UAV1_lower": set(),  # 已从UAV2分配到UAV1的下部分ID集合
            "UAV2_to_UAV3_lower": set(),  # 已从UAV2分配到UAV3的下部分ID集合
            "UAV3_to_UAV2_lower": set()   # 已从UAV3分配到UAV2的下部分ID集合
        }
    
    # 分配基于摄像头和位置的ID
    if camera_id == "UAV1":
        # 处理UAV1中的新车辆
        
        # 上部分车道（从右到左）- 使用UAV2_to_UAV1_upper队列中的ID
        if is_upper and self._is_in_region(position, camera_id, "overlap_next_upper"):
            queue_key = "UAV2_to_UAV1_upper"
            used_key = queue_key
            while self.waiting_queues[queue_key]:
                # 获取但不移除队首ID，先检查是否已使用
                assigned_id = self.waiting_queues[queue_key][0]
                
                # 检查ID是否已被分配
                if assigned_id in self.used_ids[used_key]:
                    # 已分配过，从队列中移除
                    self.waiting_queues[queue_key].pop(0)
                    continue
                
                # 找到一个未使用的ID，从队列中移除并标记为已使用
                self.waiting_queues[queue_key].pop(0)
                self.used_ids[used_key].add(assigned_id)
                
                print(f"Assigning global ID {assigned_id} from UAV2 to vehicle {tracker_id} in UAV1 upper area (right to left)")
                return assigned_id
        
        # 下部分车道（从左到右）- 使用UAV2_to_UAV1_lower队列中的ID
        elif not is_upper and self._is_in_region(position, camera_id, "overlap_next_lower"):
            queue_key = "UAV2_to_UAV1_lower"
            used_key = queue_key
            while self.waiting_queues[queue_key]:
                assigned_id = self.waiting_queues[queue_key][0]
                
                if assigned_id in self.used_ids[used_key]:
                    self.waiting_queues[queue_key].pop(0)
                    continue
                
                self.waiting_queues[queue_key].pop(0)
                self.used_ids[used_key].add(assigned_id)
                
                print(f"Assigning global ID {assigned_id} from UAV2 to vehicle {tracker_id} in UAV1 lower area (left to right)")
                return assigned_id
    
    elif camera_id == "UAV2":
        # 处理UAV2中的新车辆
        is_in_left_side = x < (3840 / 2)  # 判断是在左半边还是右半边
        
        if is_in_left_side:
            # 左侧上部分（从右到左）- 使用UAV1_to_UAV2_upper队列中的ID
            if is_upper and self._is_in_region(position, camera_id, "overlap_prev_upper"):
                queue_key = "UAV1_to_UAV2_upper"
                used_key = queue_key
                while self.waiting_queues[queue_key]:
                    assigned_id = self.waiting_queues[queue_key][0]
                    
                    if assigned_id in self.used_ids[used_key]:
                        self.waiting_queues[queue_key].pop(0)
                        continue
                    
                    self.waiting_queues[queue_key].pop(0)
                    self.used_ids[used_key].add(assigned_id)
                    
                    print(f"Assigning global ID {assigned_id} from UAV1 to vehicle {tracker_id} in UAV2 left upper area (right to left)")
                    return assigned_id
            
            # 左侧下部分（从左到右）- 使用UAV1_to_UAV2_lower队列中的ID
            elif not is_upper and self._is_in_region(position, camera_id, "overlap_prev_lower"):
                queue_key = "UAV1_to_UAV2_lower"
                used_key = queue_key
                while self.waiting_queues[queue_key]:
                    assigned_id = self.waiting_queues[queue_key][0]
                    
                    if assigned_id in self.used_ids[used_key]:
                        self.waiting_queues[queue_key].pop(0)
                        continue
                    
                    self.waiting_queues[queue_key].pop(0)
                    self.used_ids[used_key].add(assigned_id)
                    
                    print(f"Assigning global ID {assigned_id} from UAV1 to vehicle {tracker_id} in UAV2 left lower area (left to right)")
                    return assigned_id
        else:  # 右半边
            # 使用移动后的middle_y来判断上下车道
            middle_y_uav2_right = middle_y + 230
            is_upper_right = y < middle_y_uav2_right
            
            # 右侧上部分（从右到左）- 使用UAV3_to_UAV2_upper队列中的ID
            if is_upper_right and self._is_in_region(position, camera_id, "overlap_next_upper"):
                queue_key = "UAV3_to_UAV2_upper"
                used_key = queue_key
                while self.waiting_queues[queue_key]:
                    assigned_id = self.waiting_queues[queue_key][0]
                    
                    if assigned_id in self.used_ids[used_key]:
                        self.waiting_queues[queue_key].pop(0)
                        continue
                    
                    self.waiting_queues[queue_key].pop(0)
                    self.used_ids[used_key].add(assigned_id)
                    
                    print(f"Assigning global ID {assigned_id} from UAV3 to vehicle {tracker_id} in UAV2 right upper area (right to left)")
                    return assigned_id
            
            # 右侧下部分（从左到右）- 使用UAV3_to_UAV2_lower队列中的ID
            elif not is_upper_right and self._is_in_region(position, camera_id, "overlap_next_lower"):
                queue_key = "UAV3_to_UAV2_lower"
                used_key = queue_key
                while self.waiting_queues[queue_key]:
                    assigned_id = self.waiting_queues[queue_key][0]
                    
                    if assigned_id in self.used_ids[used_key]:
                        self.waiting_queues[queue_key].pop(0)
                        continue
                    
                    self.waiting_queues[queue_key].pop(0)
                    self.used_ids[used_key].add(assigned_id)
                    
                    print(f"Assigning global ID {assigned_id} from UAV3 to vehicle {tracker_id} in UAV2 right lower area (left to right)")
                    return assigned_id
    
    elif camera_id == "UAV3":
        # 处理UAV3中的新车辆
        
        # 上部分（从右到左）- 使用UAV2_to_UAV3_upper队列中的ID
        if is_upper and self._is_in_region(position, camera_id, "overlap_prev_upper"):
            queue_key = "UAV2_to_UAV3_upper"
            used_key = queue_key
            while self.waiting_queues[queue_key]:
                assigned_id = self.waiting_queues[queue_key][0]
                
                if assigned_id in self.used_ids[used_key]:
                    self.waiting_queues[queue_key].pop(0)
                    continue
                
                self.waiting_queues[queue_key].pop(0)
                self.used_ids[used_key].add(assigned_id)
                
                print(f"Assigning global ID {assigned_id} from UAV2 to vehicle {tracker_id} in UAV3 upper area (right to left)")
                return assigned_id
        
        # 下部分（从左到右）- 使用UAV2_to_UAV3_lower队列中的ID
        elif not is_upper and self._is_in_region(position, camera_id, "overlap_prev_lower"):
            queue_key = "UAV2_to_UAV3_lower"
            used_key = queue_key
            while self.waiting_queues[queue_key]:
                assigned_id = self.waiting_queues[queue_key][0]
                
                if assigned_id in self.used_ids[used_key]:
                    self.waiting_queues[queue_key].pop(0)
                    continue
                
                self.waiting_queues[queue_key].pop(0)
                self.used_ids[used_key].add(assigned_id)
                
                print(f"Assigning global ID {assigned_id} from UAV2 to vehicle {tracker_id} in UAV3 lower area (left to right)")
                return assigned_id
    
    return None  # 没有合适的ID可分配

# 添加清理函数，可以定期调用
def _cleanup_used_ids(self):
    """清理长时间未使用的已分配ID，防止内存无限增长"""
    if not hasattr(self, 'used_ids'):
        return
    
    # 在调试阶段打印每个队列和已使用ID信息
    if hasattr(self, 'waiting_queues') and hasattr(self, 'used_ids'):
        print("\n=== Queue and Used IDs Status ===")
        for key in self.waiting_queues:
            print(f"{key} queue: {self.waiting_queues[key]}")
            print(f"{key} used IDs: {self.used_ids[key]}")
        print("======================\n") 