import sys
import cv2
import numpy as np
import json
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                            QPushButton, QLabel, QComboBox, QFileDialog, QSlider, QMessageBox,
                            QGroupBox, QRadioButton, QButtonGroup, QScrollArea)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QColor


class RegionAnnotator(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Camera Region Annotator")
        self.setGeometry(100, 100, 1200, 800)
        
        # Initialize variables
        self.video_path = None
        self.cap = None
        self.current_frame = None
        self.frame_count = 0
        self.current_frame_idx = 0
        self.regions = {}
        self.current_camera = "UAV1"
        self.current_region_type = "entry"
        self.current_region = []
        self.drawing = False
        self.editing_idx = -1
        self.region_colors = {
            "entry": (0, 255, 0),  # Green
            "exit": (0, 0, 255),   # Red
            "overlap_prev": (0, 255, 255),  # Yellow
            "overlap_next": (0, 255, 255)   # Yellow
        }
        
        # Initialize region data structures
        for camera in ["UAV1", "UAV2", "UAV3"]:
            self.regions[camera] = {}
            
        # Setup UI
        self.setup_ui()
        
    def setup_ui(self):
        # Main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # Top control area
        top_controls = QHBoxLayout()
        
        # File selection
        self.load_btn = QPushButton("Load Video")
        self.load_btn.clicked.connect(self.load_video)
        self.file_label = QLabel("No video loaded")
        top_controls.addWidget(self.load_btn)
        top_controls.addWidget(self.file_label)
        
        # Camera selection
        camera_group = QGroupBox("Camera")
        camera_layout = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["UAV1", "UAV2", "UAV3"])
        self.camera_combo.currentTextChanged.connect(self.change_camera)
        camera_layout.addWidget(self.camera_combo)
        camera_group.setLayout(camera_layout)
        top_controls.addWidget(camera_group)
        
        # Region type selection
        region_group = QGroupBox("Region Type")
        region_layout = QHBoxLayout()
        self.region_combo = QComboBox()
        self.region_combo.addItems(["entry", "exit", "overlap_prev", "overlap_next"])
        self.region_combo.currentTextChanged.connect(self.change_region_type)
        region_layout.addWidget(self.region_combo)
        region_group.setLayout(region_layout)
        top_controls.addWidget(region_group)
        
        # Add to main layout
        main_layout.addLayout(top_controls)
        
        # Middle frame display area and tools
        middle_layout = QHBoxLayout()
        
        # Video frame display
        self.frame_label = QLabel()
        self.frame_label.setMinimumSize(800, 600)
        self.frame_label.setAlignment(Qt.AlignCenter)
        self.frame_label.setStyleSheet("border: 1px solid black;")
        self.frame_label.mousePressEvent = self.mouse_press
        self.frame_label.mouseMoveEvent = self.mouse_move
        self.frame_label.mouseReleaseEvent = self.mouse_release
        middle_layout.addWidget(self.frame_label, stretch=4)
        
        # Right side tool panel
        tools_layout = QVBoxLayout()
        
        # Operation buttons
        self.undo_btn = QPushButton("Undo Last Point")
        self.undo_btn.clicked.connect(self.undo_last_point)
        tools_layout.addWidget(self.undo_btn)
        
        self.clear_btn = QPushButton("Clear Current Region")
        self.clear_btn.clicked.connect(self.clear_current_region)
        tools_layout.addWidget(self.clear_btn)
        
        self.save_btn = QPushButton("Save Current Region")
        self.save_btn.clicked.connect(self.save_current_region)
        tools_layout.addWidget(self.save_btn)
        
        tools_layout.addStretch()
        
        # Current region information
        region_info_group = QGroupBox("Current Region")
        region_info_layout = QVBoxLayout()
        self.region_info_label = QLabel("No points added")
        region_info_layout.addWidget(self.region_info_label)
        region_info_group.setLayout(region_info_layout)
        tools_layout.addWidget(region_info_group)
        
        # All regions information
        all_regions_group = QGroupBox("All Regions")
        all_regions_layout = QVBoxLayout()
        
        # Use scroll area to display all regions
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_widget = QWidget()
        self.all_regions_layout = QVBoxLayout(scroll_widget)
        scroll_area.setWidget(scroll_widget)
        all_regions_layout.addWidget(scroll_area)
        
        all_regions_group.setLayout(all_regions_layout)
        tools_layout.addWidget(all_regions_group)
        
        # Export button
        self.export_btn = QPushButton("Export Regions to JSON")
        self.export_btn.clicked.connect(self.export_regions)
        tools_layout.addWidget(self.export_btn)
        
        middle_layout.addLayout(tools_layout, stretch=1)
        main_layout.addLayout(middle_layout)
        
        # Bottom control bar (video slider)
        bottom_layout = QHBoxLayout()
        
        self.prev_frame_btn = QPushButton("<<<")
        self.prev_frame_btn.clicked.connect(self.prev_frame)
        bottom_layout.addWidget(self.prev_frame_btn)
        
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self.slider_changed)
        bottom_layout.addWidget(self.frame_slider)
        
        self.next_frame_btn = QPushButton(">>>")
        self.next_frame_btn.clicked.connect(self.next_frame)
        bottom_layout.addWidget(self.next_frame_btn)
        
        self.frame_num_label = QLabel("0/0")
        bottom_layout.addWidget(self.frame_num_label)
        
        main_layout.addLayout(bottom_layout)
        
        # Initialize UI state
        self.update_ui_state()
    
    def load_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Video File", "", "Video Files (*.mp4 *.avi *.mov);;All Files (*)")
        if not file_path:
            return
            
        self.video_path = file_path
        self.cap = cv2.VideoCapture(file_path)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.current_frame_idx = 0
        
        if self.frame_count > 0:
            self.frame_slider.setEnabled(True)
            self.frame_slider.setMinimum(0)
            self.frame_slider.setMaximum(self.frame_count - 1)
            self.frame_slider.setValue(0)
            
            self.file_label.setText(f"Loaded: {file_path.split('/')[-1]}")
            self.load_frame(0)
        else:
            QMessageBox.warning(self, "Error", "Could not load video or video has no frames.")
    
    def load_frame(self, frame_idx):
        if not self.cap:
            return
            
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        
        if ret:
            self.current_frame = frame.copy()
            self.display_frame()
            self.frame_num_label.setText(f"{frame_idx+1}/{self.frame_count}")
        else:
            QMessageBox.warning(self, "Error", "Could not read frame.")
    
    def display_frame(self):
        if self.current_frame is None:
            return
            
        # Use a copy of the current frame for drawing
        display_frame = self.current_frame.copy()
        
        # Draw all saved regions for the current camera
        current_camera_regions = self.regions.get(self.current_camera, {})
        for region_type, points in current_camera_regions.items():
            if len(points) >= 3:  # At least 3 points needed to form a polygon
                color = self.region_colors.get(region_type, (255, 255, 255))
                cv2.polylines(display_frame, [np.array(points, np.int32)], True, color, 2)
                
                # Add semi-transparent fill
                overlay = display_frame.copy()
                cv2.fillPoly(overlay, [np.array(points, np.int32)], color)
                alpha = 0.3
                cv2.addWeighted(overlay, alpha, display_frame, 1-alpha, 0, display_frame)
                
                # Add region label
                centroid = np.mean(points, axis=0, dtype=np.int32)
                cv2.putText(display_frame, region_type, (centroid[0], centroid[1]),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Draw the current region being created
        if len(self.current_region) > 0:
            color = self.region_colors.get(self.current_region_type, (255, 255, 255))
            
            # Draw placed points
            for point in self.current_region:
                cv2.circle(display_frame, point, 5, color, -1)
            
            # Connect placed points
            if len(self.current_region) > 1:
                for i in range(len(self.current_region) - 1):
                    cv2.line(display_frame, self.current_region[i], self.current_region[i+1], color, 2)
                
                # If more than 2 points, connect the last point to the first point to form a closed polygon
                if len(self.current_region) > 2:
                    cv2.line(display_frame, self.current_region[-1], self.current_region[0], color, 2, cv2.LINE_AA)
        
        # Convert OpenCV image to Qt image and display
        h, w, c = display_frame.shape
        q_img = QImage(display_frame.data, w, h, w * c, QImage.Format_RGB888).rgbSwapped()
        self.frame_label.setPixmap(QPixmap.fromImage(q_img).scaled(
            self.frame_label.width(), self.frame_label.height(), 
            Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def mouse_press(self, event):
        if self.current_frame is None:
            return
            
        pos = event.pos()
        
        # Convert Qt coordinates to actual image coordinates
        label_size = self.frame_label.size()
        pixmap_size = self.frame_label.pixmap().size()
        
        # Calculate scaling factor
        scale_x = pixmap_size.width() / self.current_frame.shape[1]
        scale_y = pixmap_size.height() / self.current_frame.shape[0]
        
        # Calculate image offset in label
        offset_x = (label_size.width() - pixmap_size.width()) // 2
        offset_y = (label_size.height() - pixmap_size.height()) // 2
        
        # Convert coordinates
        img_x = int((pos.x() - offset_x) / scale_x)
        img_y = int((pos.y() - offset_y) / scale_y)
        
        # Ensure coordinates are within image range
        if 0 <= img_x < self.current_frame.shape[1] and 0 <= img_y < self.current_frame.shape[0]:
            self.current_region.append((img_x, img_y))
            self.update_region_info()
            self.display_frame()
    
    def mouse_move(self, event):
        # If real-time preview of line is needed, it can be implemented here
        pass
    
    def mouse_release(self, event):
        # No special processing needed when mouse is released
        pass
    
    def undo_last_point(self):
        if len(self.current_region) > 0:
            self.current_region.pop()
            self.update_region_info()
            self.display_frame()
    
    def clear_current_region(self):
        self.current_region = []
        self.update_region_info()
        self.display_frame()
    
    def save_current_region(self):
        if len(self.current_region) < 3:
            QMessageBox.warning(self, "Warning", "Need at least 3 points to form a region.")
            return
            
        self.regions[self.current_camera][self.current_region_type] = self.current_region.copy()
        self.update_regions_display()
        self.clear_current_region()
        QMessageBox.information(self, "Success", f"Region '{self.current_region_type}' saved for camera '{self.current_camera}'.")
    
    def change_camera(self, camera):
        self.current_camera = camera
        self.clear_current_region()
        self.update_regions_display()
        self.display_frame()
    
    def change_region_type(self, region_type):
        self.current_region_type = region_type
        self.clear_current_region()
        self.display_frame()
    
    def update_region_info(self):
        if len(self.current_region) == 0:
            self.region_info_label.setText("No points added")
        else:
            points_text = "\n".join([f"Point {i+1}: {p}" for i, p in enumerate(self.current_region)])
            self.region_info_label.setText(points_text)
    
    def update_regions_display(self):
        # Clear existing region display
        while self.all_regions_layout.count():
            item = self.all_regions_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        # Display regions for the current camera
        for region_type, points in self.regions.get(self.current_camera, {}).items():
            if not points:
                continue
                
            region_label = QLabel(f"{region_type}: {points}")
            region_label.setWordWrap(True)
            region_label.setStyleSheet(f"color: rgb{self.region_colors.get(region_type, (0,0,0))}")
            self.all_regions_layout.addWidget(region_label)
            
            # Add delete button
            delete_btn = QPushButton(f"Delete {region_type}")
            delete_btn.clicked.connect(lambda checked, rt=region_type: self.delete_region(rt))
            self.all_regions_layout.addWidget(delete_btn)
            
            # Add separator
            separator = QLabel()
            separator.setStyleSheet("border-top: 1px solid #ccc; margin: 5px 0;")
            self.all_regions_layout.addWidget(separator)
        
        self.all_regions_layout.addStretch()
    
    def delete_region(self, region_type):
        if region_type in self.regions[self.current_camera]:
            del self.regions[self.current_camera][region_type]
            self.update_regions_display()
            self.display_frame()
    
    def export_regions(self):
        if not any(self.regions.values()):
            QMessageBox.warning(self, "Warning", "No regions to export.")
            return
            
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Regions JSON", "", "JSON Files (*.json);;All Files (*)")
        if not file_path:
            return
            
        # Convert to expected format
        formatted_regions = {
            "overlap_regions": {},
            "camera_regions": {}
        }
        
        # Process overlap regions
        for camera1, camera2 in [("UAV1", "UAV2"), ("UAV2", "UAV3")]:
            key = f"{camera1}_{camera2}"
            formatted_regions["overlap_regions"][key] = {}
            
            # Check camera1's overlap_next
            if "overlap_next" in self.regions.get(camera1, {}):
                formatted_regions["overlap_regions"][key][f"{camera1}_region"] = self.regions[camera1]["overlap_next"]
            
            # Check camera2's overlap_prev
            if "overlap_prev" in self.regions.get(camera2, {}):
                formatted_regions["overlap_regions"][key][f"{camera2}_region"] = self.regions[camera2]["overlap_prev"]
            
            # Add transition time
            formatted_regions["overlap_regions"][key]["transition_time"] = 3.0
        
        # Process camera regions
        for camera in ["UAV1", "UAV2", "UAV3"]:
            formatted_regions["camera_regions"][camera] = {}
            
            # Add various regions
            for region_type, points in self.regions.get(camera, {}).items():
                formatted_regions["camera_regions"][camera][region_type] = points
        
        # Save as JSON
        with open(file_path, 'w') as f:
            json.dump(formatted_regions, f, indent=4)
        
        QMessageBox.information(self, "Success", f"Regions exported to {file_path}")
    
    def prev_frame(self):
        if self.current_frame_idx > 0:
            self.current_frame_idx -= 1
            self.frame_slider.setValue(self.current_frame_idx)
    
    def next_frame(self):
        if self.current_frame_idx < self.frame_count - 1:
            self.current_frame_idx += 1
            self.frame_slider.setValue(self.current_frame_idx)
    
    def slider_changed(self, value):
        if value != self.current_frame_idx:
            self.current_frame_idx = value
            self.load_frame(value)
    
    def update_ui_state(self):
        # Update UI state (enable/disable controls)
        has_video = self.cap is not None
        
        self.prev_frame_btn.setEnabled(has_video and self.current_frame_idx > 0)
        self.next_frame_btn.setEnabled(has_video and self.current_frame_idx < self.frame_count - 1)
        self.frame_slider.setEnabled(has_video)
        self.save_btn.setEnabled(len(self.current_region) >= 3)
        self.clear_btn.setEnabled(len(self.current_region) > 0)
        self.undo_btn.setEnabled(len(self.current_region) > 0)
    
    # Window close event
    def closeEvent(self, event):
        if self.cap:
            self.cap.release()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RegionAnnotator()
    window.show()
    sys.exit(app.exec_())