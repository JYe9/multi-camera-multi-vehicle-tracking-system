import time


def _simple_cross_camera_matching(self, camera_id, global_id, is_in_overlap_region, current_time):
    """
    Update cross-camera ID transfer queues using lane-aware overlap events.

    When a vehicle enters an overlap region, its global ID is inserted into the
    corresponding directional queue for downstream camera association.
    """
    # Get current position and derive lane segment
    position = self.vehicle_metadata[global_id]['position']
    x, y = position
    middle_y = 1225  # Keep consistent with tracker initialization
    
    # UAV1 overlap regions use a +130 px Y offset
    if camera_id == "UAV1":
        middle_y_uav1 = middle_y + 130
        is_upper = y < middle_y_uav1
    elif camera_id == "UAV2":
        # UAV2 left side uses base threshold, right side uses +230 px offset
        is_in_left_side = x < (3840 / 2)  # Determine whether the point is on the left half
        
        if is_in_left_side:
            is_upper = y < middle_y
        else:  # Right half
            middle_y_uav2_right = middle_y + 230
            is_upper = y < middle_y_uav2_right
    elif camera_id == "UAV3":
        # UAV3 overlap regions use a -250 px Y offset
        middle_y_uav3 = middle_y - 250
        is_upper = y < middle_y_uav3
    else:
        is_upper = y < middle_y
    
    # Initialize waiting queues and assigned-ID sets when needed
    if not hasattr(self, 'waiting_queues'):
        self.waiting_queues = {
            # Upper lanes (right-to-left traffic)
            "UAV1_to_UAV2_upper": [],  # Upper-lane ID queue from UAV1 to UAV2
            "UAV2_to_UAV1_upper": [],  # Upper-lane ID queue from UAV2 to UAV1
            "UAV2_to_UAV3_upper": [],  # Upper-lane ID queue from UAV2 to UAV3
            "UAV3_to_UAV2_upper": [],  # Upper-lane ID queue from UAV3 to UAV2
            
            # Lower lanes (left-to-right traffic)
            "UAV1_to_UAV2_lower": [],  # Lower-lane ID queue from UAV1 to UAV2
            "UAV2_to_UAV1_lower": [],  # Lower-lane ID queue from UAV2 to UAV1
            "UAV2_to_UAV3_lower": [],  # Lower-lane ID queue from UAV2 to UAV3
            "UAV3_to_UAV2_lower": []   # Lower-lane ID queue from UAV3 to UAV2
        }
        
    # Initialize per-queue assigned ID sets when needed
    if not hasattr(self, 'used_ids'):
        self.used_ids = {
            # Upper lanes
            "UAV1_to_UAV2_upper": set(),  # IDs assigned from UAV1 to UAV2 (upper lane)
            "UAV2_to_UAV1_upper": set(),  # IDs assigned from UAV2 to UAV1 (upper lane)
            "UAV2_to_UAV3_upper": set(),  # IDs assigned from UAV2 to UAV3 (upper lane)
            "UAV3_to_UAV2_upper": set(),  # IDs assigned from UAV3 to UAV2 (upper lane)
            
            # Lower lanes
            "UAV1_to_UAV2_lower": set(),  # IDs assigned from UAV1 to UAV2 (lower lane)
            "UAV2_to_UAV1_lower": set(),  # IDs assigned from UAV2 to UAV1 (lower lane)
            "UAV2_to_UAV3_lower": set(),  # IDs assigned from UAV2 to UAV3 (lower lane)
            "UAV3_to_UAV2_lower": set()   # IDs assigned from UAV3 to UAV2 (lower lane)
        }
    
    # Register IDs when vehicles enter overlap regions
    if is_in_overlap_region:
        if camera_id == "UAV1":
            # Handle vehicles in UAV1 regions
            
            # Upper lane (right-to-left)
            if is_upper and self._is_in_region(position, camera_id, "overlap_next_upper"):
                queue_key = "UAV1_to_UAV2_upper"
                if (global_id not in self.waiting_queues[queue_key] and 
                    global_id not in self.used_ids[queue_key]):
                    self.waiting_queues[queue_key].append(global_id)
                    print(f"Vehicle {global_id} in UAV1 upper overlap area, added to UAV2 upper waiting queue (right to left)")
            
            # Lower lane (left-to-right)
            elif not is_upper and self._is_in_region(position, camera_id, "overlap_next_lower"):
                queue_key = "UAV1_to_UAV2_lower"
                if (global_id not in self.waiting_queues[queue_key] and 
                    global_id not in self.used_ids[queue_key]):
                    self.waiting_queues[queue_key].append(global_id)
                    print(f"Vehicle {global_id} in UAV1 lower overlap area, added to UAV2 lower waiting queue (left to right)")
        
        elif camera_id == "UAV2":
            # Handle vehicles in UAV2 regions
            is_in_left_side = x < (3840 / 2)  # Determine whether the point is on the left half
            
            if is_in_left_side:
                # Left upper overlap region (right-to-left)
                if is_upper and self._is_in_region(position, camera_id, "overlap_prev_upper"):
                    queue_key = "UAV2_to_UAV1_upper"
                    if (global_id not in self.waiting_queues[queue_key] and 
                        global_id not in self.used_ids[queue_key]):
                        self.waiting_queues[queue_key].append(global_id)
                        print(f"Vehicle {global_id} in UAV2 left upper overlap area, added to UAV1 upper waiting queue (right to left)")
                
                # Left lower overlap region (left-to-right)
                elif not is_upper and self._is_in_region(position, camera_id, "overlap_prev_lower"):
                    queue_key = "UAV2_to_UAV1_lower"
                    if (global_id not in self.waiting_queues[queue_key] and 
                        global_id not in self.used_ids[queue_key]):
                        self.waiting_queues[queue_key].append(global_id)
                        print(f"Vehicle {global_id} in UAV2 left lower overlap area, added to UAV1 lower waiting queue (left to right)")
            else:  # Right half
                # Use right-side threshold with +230 px offset
                middle_y_uav2_right = middle_y + 230
                is_upper_right = y < middle_y_uav2_right
                
                # Right upper overlap region (right-to-left)
                if is_upper_right and self._is_in_region(position, camera_id, "overlap_next_upper"):
                    queue_key = "UAV2_to_UAV3_upper"
                    if (global_id not in self.waiting_queues[queue_key] and 
                        global_id not in self.used_ids[queue_key]):
                        self.waiting_queues[queue_key].append(global_id)
                        print(f"Vehicle {global_id} in UAV2 right upper overlap area, added to UAV3 upper waiting queue (right to left)")
                
                # Right lower overlap region (left-to-right)
                elif not is_upper_right and self._is_in_region(position, camera_id, "overlap_next_lower"):
                    queue_key = "UAV2_to_UAV3_lower"
                    if (global_id not in self.waiting_queues[queue_key] and 
                        global_id not in self.used_ids[queue_key]):
                        self.waiting_queues[queue_key].append(global_id)
                        print(f"Vehicle {global_id} in UAV2 right lower overlap area, added to UAV3 lower waiting queue (left to right)")
        
        elif camera_id == "UAV3":
            # Handle vehicles in UAV3 regions
            
            # Upper overlap region (right-to-left)
            if is_upper and self._is_in_region(position, camera_id, "overlap_prev_upper"):
                queue_key = "UAV3_to_UAV2_upper"
                if (global_id not in self.waiting_queues[queue_key] and 
                    global_id not in self.used_ids[queue_key]):
                    self.waiting_queues[queue_key].append(global_id)
                    print(f"Vehicle {global_id} in UAV3 upper overlap area, added to UAV2 upper waiting queue (right to left)")
            
            # Lower overlap region (left-to-right)
            elif not is_upper and self._is_in_region(position, camera_id, "overlap_prev_lower"):
                queue_key = "UAV3_to_UAV2_lower"
                if (global_id not in self.waiting_queues[queue_key] and 
                    global_id not in self.used_ids[queue_key]):
                    self.waiting_queues[queue_key].append(global_id)
                    print(f"Vehicle {global_id} in UAV3 lower overlap area, added to UAV2 lower waiting queue (left to right)")
    
    return None  # No ID reassignment required at this stage

def _assign_id_from_queue(self, camera_id, tracker_id):
    """
    Assign a global ID to a new local track using cross-camera candidates.

    Returns:
        int | None: Matched global ID, or None if no candidate is suitable.
    """
    # Get current position of the local track
    position = None
    for track_id, coords in self.coordinates[camera_id].items():
        if track_id == tracker_id and coords:
            position = coords[-1]
            break
    
    if position is None:
        return None
    
    # Determine lane segment
    x, y = position
    middle_y = 1225  # Keep consistent with tracker initialization
    
    # UAV1 overlap regions use a +130 px Y offset
    if camera_id == "UAV1":
        middle_y_uav1 = middle_y + 130
        is_upper = y < middle_y_uav1
    elif camera_id == "UAV2":
        # UAV2 left side uses base threshold, right side uses +230 px offset
        is_in_left_side = x < (3840 / 2)  # Determine whether the point is on the left half
        
        if is_in_left_side:
            is_upper = y < middle_y
        else:  # Right half
            middle_y_uav2_right = middle_y + 230
            is_upper = y < middle_y_uav2_right
    elif camera_id == "UAV3":
        # UAV3 overlap regions use a -250 px Y offset
        middle_y_uav3 = middle_y - 250
        is_upper = y < middle_y_uav3
    else:
        is_upper = y < middle_y
    
    # Attempt metadata-based matching from waiting candidates first
    expected_source = None
    expected_lane = "upper" if is_upper else "lower"
    if camera_id == "UAV1":
        expected_source = "UAV2"
    elif camera_id == "UAV2":
        expected_source = "UAV1" if x < (3840 / 2) else "UAV3"
    elif camera_id == "UAV3":
        expected_source = "UAV2"

    current_camera_ids = {
        gid
        for cam_tracker, gid in self.global_id_mapping.items()
        if cam_tracker.startswith(f"{camera_id}_")
    }

    best_match_index = None
    best_match_id = None
    best_match_score = float("-inf")
    now = time.time()

    for idx, item in enumerate(self.waiting_vehicles.get(camera_id, [])):
        # Support both legacy (4-field) and current (6-field) tuple formats
        candidate_id = item[0]
        candidate_ts = item[1]
        candidate_pos = item[2] if len(item) > 2 else None
        candidate_meta = item[3] if len(item) > 3 and isinstance(item[3], dict) else {}
        candidate_source = item[4] if len(item) > 4 else None
        candidate_lane = item[5] if len(item) > 5 else None

        # Skip IDs already active in this camera
        if candidate_id in current_camera_ids:
            continue

        # Apply source-camera and lane constraints
        if expected_source is not None and candidate_source is not None and candidate_source != expected_source:
            continue
        if expected_lane is not None and candidate_lane is not None and candidate_lane != expected_lane:
            continue

        # Exclude stale candidates
        if isinstance(candidate_ts, (int, float)) and (now - candidate_ts) > (self.match_timeout * 2):
            continue

        score = 1.0  # Base score

        # Temporal proximity: more recent candidates receive higher score
        if isinstance(candidate_ts, (int, float)):
            dt = abs(now - candidate_ts)
            score += max(0.0, 2.0 - dt / 2.0)

        # Spatial proximity near overlap boundaries
        if isinstance(candidate_pos, (tuple, list)) and len(candidate_pos) == 2:
            cx, cy = candidate_pos
            score += max(0.0, 2.0 - abs(y - cy) / 200.0)
            score += max(0.0, 1.0 - abs(x - cx) / 600.0)

        # Direction consistency with lane flow
        direction = candidate_meta.get("direction")
        if direction:
            west_like = {"W", "NW", "SW"}
            east_like = {"E", "NE", "SE"}
            if expected_lane == "upper":
                if direction in west_like:
                    score += 1.0
                elif direction in east_like:
                    score -= 0.5
            else:
                if direction in east_like:
                    score += 1.0
                elif direction in west_like:
                    score -= 0.5

        if score > best_match_score:
            best_match_score = score
            best_match_id = candidate_id
            best_match_index = idx

    # Accept metadata match only if confidence is high enough
    if best_match_id is not None and best_match_score >= 2.5:
        self.waiting_vehicles[camera_id].pop(best_match_index)

        # Keep FIFO structures consistent by removing the selected ID globally
        if hasattr(self, "waiting_queues"):
            for queue_key in self.waiting_queues:
                while best_match_id in self.waiting_queues[queue_key]:
                    self.waiting_queues[queue_key].remove(best_match_id)

        if hasattr(self, "used_ids"):
            for used_key in self.used_ids:
                self.used_ids[used_key].add(best_match_id)

        print(
            f"Assigning global ID {best_match_id} to vehicle {tracker_id} in {camera_id} "
            f"by metadata matching (score={best_match_score:.2f})"
        )
        return best_match_id

    # Initialize waiting queues when needed
    if not hasattr(self, 'waiting_queues'):
        self.waiting_queues = {
            # Upper lanes (right-to-left traffic)
            "UAV1_to_UAV2_upper": [],  # Upper-lane ID queue from UAV1 to UAV2
            "UAV2_to_UAV1_upper": [],  # Upper-lane ID queue from UAV2 to UAV1
            "UAV2_to_UAV3_upper": [],  # Upper-lane ID queue from UAV2 to UAV3
            "UAV3_to_UAV2_upper": [],  # Upper-lane ID queue from UAV3 to UAV2
            
            # Lower lanes (left-to-right traffic)
            "UAV1_to_UAV2_lower": [],  # Lower-lane ID queue from UAV1 to UAV2
            "UAV2_to_UAV1_lower": [],  # Lower-lane ID queue from UAV2 to UAV1
            "UAV2_to_UAV3_lower": [],  # Lower-lane ID queue from UAV2 to UAV3
            "UAV3_to_UAV2_lower": []   # Lower-lane ID queue from UAV3 to UAV2
        }
    
    # Initialize per-queue assigned ID sets when needed
    if not hasattr(self, 'used_ids'):
        self.used_ids = {
            # Upper lanes
            "UAV1_to_UAV2_upper": set(),  # IDs assigned from UAV1 to UAV2 (upper lane)
            "UAV2_to_UAV1_upper": set(),  # IDs assigned from UAV2 to UAV1 (upper lane)
            "UAV2_to_UAV3_upper": set(),  # IDs assigned from UAV2 to UAV3 (upper lane)
            "UAV3_to_UAV2_upper": set(),  # IDs assigned from UAV3 to UAV2 (upper lane)
            
            # Lower lanes
            "UAV1_to_UAV2_lower": set(),  # IDs assigned from UAV1 to UAV2 (lower lane)
            "UAV2_to_UAV1_lower": set(),  # IDs assigned from UAV2 to UAV1 (lower lane)
            "UAV2_to_UAV3_lower": set(),  # IDs assigned from UAV2 to UAV3 (lower lane)
            "UAV3_to_UAV2_lower": set()   # IDs assigned from UAV3 to UAV2 (lower lane)
        }
    
    # Assign IDs based on camera side and lane position
    if camera_id == "UAV1":
        # Handle new vehicles in UAV1
        
        # Upper lane (right-to-left): consume IDs from UAV2_to_UAV1_upper
        if is_upper and self._is_in_region(position, camera_id, "overlap_next_upper"):
            queue_key = "UAV2_to_UAV1_upper"
            used_key = queue_key
            while self.waiting_queues[queue_key]:
                # Peek head ID before removal to verify assignment state
                assigned_id = self.waiting_queues[queue_key][0]
                
                # Skip IDs already assigned in this queue
                if assigned_id in self.used_ids[used_key]:
                    # Already assigned, remove and continue
                    self.waiting_queues[queue_key].pop(0)
                    continue
                
                # Assign first valid ID and mark as used
                self.waiting_queues[queue_key].pop(0)
                self.used_ids[used_key].add(assigned_id)
                
                print(f"Assigning global ID {assigned_id} from UAV2 to vehicle {tracker_id} in UAV1 upper area (right to left)")
                return assigned_id
        
        # Lower lane (left-to-right): consume IDs from UAV2_to_UAV1_lower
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
        # Handle new vehicles in UAV2
        is_in_left_side = x < (3840 / 2)  # Determine whether the point is on the left half
        
        if is_in_left_side:
            # Left upper lane (right-to-left): consume UAV1_to_UAV2_upper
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
            
            # Left lower lane (left-to-right): consume UAV1_to_UAV2_lower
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
        else:  # Right half
            # Use right-side threshold with +230 px offset
            middle_y_uav2_right = middle_y + 230
            is_upper_right = y < middle_y_uav2_right
            
            # Right upper lane (right-to-left): consume UAV3_to_UAV2_upper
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
            
            # Right lower lane (left-to-right): consume UAV3_to_UAV2_lower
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
        # Handle new vehicles in UAV3
        
        # Upper lane (right-to-left): consume UAV2_to_UAV3_upper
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
        
        # Lower lane (left-to-right): consume UAV2_to_UAV3_lower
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
    
    return None  # No suitable ID available

# Maintenance helper for periodic diagnostics
def _cleanup_used_ids(self):
    """Inspect queue and used-ID status for long-running sessions."""
    if not hasattr(self, 'used_ids'):
        return
    
    # Print queue and used-ID details for diagnostics
    if hasattr(self, 'waiting_queues') and hasattr(self, 'used_ids'):
        print("\n=== Queue and Used IDs Status ===")
        for key in self.waiting_queues:
            print(f"{key} queue: {self.waiting_queues[key]}")
            print(f"{key} used IDs: {self.used_ids[key]}")
        print("======================\n") 