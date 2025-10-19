import cv2
import numpy as np
from ultralytics import YOLO
import os
from datetime import datetime

# =========================
# Camera Handler Developer
# =========================
class CameraHandler:
    def __init__(self, source, output_file=None):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video source: {source}")
        self.output_file = output_file
        self.writer = None
        self.frame_size = None
    
    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        # Initialize video writer on first frame if output file is specified
        if self.output_file and self.writer is None:
            height, width = frame.shape[:2]
            self.frame_size = (width, height)
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            self.writer = cv2.VideoWriter(self.output_file, fourcc, 20.0, self.frame_size)
        
        return frame
    
    def write_frame(self, frame):
        if self.writer is not None:
            self.writer.write(frame)
    
    def release(self):
        self.cap.release()
        if self.writer is not None:
            self.writer.release()

# =========================
# Pose Detector with YOLOv8
# =========================
class PoseDetector:
    def __init__(self):
        # Load YOLOv8 pose model
        self.model = YOLO('yolov8n-pose.pt')
        
        # YOLO pose keypoints indices (COCO format)
        self.KEYPOINT_NAMES = {
            5: 'left_shoulder', 6: 'right_shoulder',
            7: 'left_elbow', 8: 'right_elbow',
            9: 'left_wrist', 10: 'right_wrist',
            11: 'left_hip', 12: 'right_hip'
        }
    
    def detect(self, frame):
        # Run YOLO pose detection
        results = self.model(frame, verbose=False)
        return results
    
    def draw_arm_landmarks(self, frame, keypoints):
        # Only draw shoulders, elbows, and wrists (no body)
        if keypoints:
            # Define connections for arms only
            connections = [
                ('left_shoulder', 'left_elbow'),
                ('left_elbow', 'left_wrist'),
                ('right_shoulder', 'right_elbow'), 
                ('right_elbow', 'right_wrist')
            ]
            
            # Draw keypoints
            for point_name, point_data in keypoints.items():
                if 'shoulder' in point_name or 'elbow' in point_name or 'wrist' in point_name:
                    x, y = int(point_data['x']), int(point_data['y'])
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            
            # Draw connections (lines between points)
            for start_point, end_point in connections:
                if start_point in keypoints and end_point in keypoints:
                    start_x = int(keypoints[start_point]['x'])
                    start_y = int(keypoints[start_point]['y'])
                    end_x = int(keypoints[end_point]['x'])
                    end_y = int(keypoints[end_point]['y'])
                    cv2.line(frame, (start_x, start_y), (end_x, end_y), (255, 0, 0), 2)
        
        return frame
    
    def get_keypoints(self, results, frame_shape):
        """Extract keypoints from YOLO results with proper error handling"""
        if not results or len(results) == 0:
            return None
        
        keypoints_dict = {}
        
        for result in results:
            # Check if keypoints exist and have data
            if (hasattr(result, 'keypoints') and 
                result.keypoints is not None and 
                result.keypoints.data is not None and 
                len(result.keypoints.data) > 0):
                
                # Get the first detection
                keypoints_data = result.keypoints.data[0].cpu().numpy()
                
                # Check if keypoints array has the expected structure
                if len(keypoints_data) >= 17:  # COCO pose has 17 keypoints
                    for idx, kp in enumerate(keypoints_data):
                        if idx in self.KEYPOINT_NAMES:
                            x, y, confidence = kp[0], kp[1], kp[2]
                            if confidence > 0.3:  # Confidence threshold
                                keypoints_dict[self.KEYPOINT_NAMES[idx]] = {
                                    'x': x, 
                                    'y': y, 
                                    'confidence': confidence
                                }
        
        return keypoints_dict if keypoints_dict else None
    
    def get_hand_to_shoulder_ratio(self, keypoints):
        """Calculate relative position of hands to shoulders"""
        left_shoulder = keypoints.get('left_shoulder')
        right_shoulder = keypoints.get('right_shoulder')
        left_wrist = keypoints.get('left_wrist')
        right_wrist = keypoints.get('right_wrist')
        
        if not all([left_shoulder, right_shoulder, left_wrist, right_wrist]):
            return None
        
        # Calculate shoulder width
        shoulder_width = abs(left_shoulder['x'] - right_shoulder['x'])
        
        # Prevent division by zero
        if shoulder_width == 0:
            return None
        
        # Calculate hand-to-hand width
        hand_width = abs(left_wrist['x'] - right_wrist['x'])
        
        # Calculate ratio (how much wider/narrower hands are compared to shoulders)
        ratio = hand_width / shoulder_width
        
        return ratio
    
    def get_body_orientation(self, keypoints):
        """Detect if body is horizontal or vertical using shoulder and hip positions"""
        if not keypoints:
            return "Unknown"
        
        left_shoulder = keypoints.get('left_shoulder')
        right_shoulder = keypoints.get('right_shoulder')
        left_hip = keypoints.get('left_hip')
        right_hip = keypoints.get('right_hip')
        
        if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
            return "Unknown"
        
        # Calculate shoulder and hip positions
        shoulder_y = (left_shoulder['y'] + right_shoulder['y']) / 2
        hip_y = (left_hip['y'] + right_hip['y']) / 2
        
        # Calculate vertical distance between shoulders and hips
        vertical_distance = abs(shoulder_y - hip_y)
        
        # If vertical distance is small, body is horizontal
        if vertical_distance < 50:
            return "Horizontal"
        elif vertical_distance > 100:
            return "Vertical"
        else:
            return "Diagonal"

# =========================
# Angle Finder Developer
# =========================
class AngleFinder:
    @staticmethod
    def calculate_angle(a, b, c):
        """Calculate angle between 3 points (a, b, c) where b is the vertex"""
        try:
            a = np.array(a)
            b = np.array(b)
            c = np.array(c)
            
            ba = a - b
            bc = c - b
            
            # Check for zero vectors
            if np.linalg.norm(ba) == 0 or np.linalg.norm(bc) == 0:
                return None
                
            cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
            cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
            angle = np.arccos(cosine_angle)
            return np.degrees(angle)
        except Exception:
            return None

# =========================
# Push-Up Counter Developer
# =========================
class PushUpCounter:
    def __init__(self):
        self.count = 0
        self.stage = None  # "up" or "down"
        self.angle_history = []
        self.hand_ratio_threshold = 1.21  # Hands must be 20% wider than shoulders
    
    def update(self, angle, hand_ratio, body_orientation):
        if angle is None or hand_ratio is None:
            return self.count
            
        # Smooth the angle detection with history
        self.angle_history.append(angle)
        if len(self.angle_history) > 5:
            self.angle_history.pop(0)
        
        smoothed_angle = np.mean(self.angle_history)
        
        # Only count push-ups if hands are wider than shoulders AND body is NOT vertical
        if hand_ratio > self.hand_ratio_threshold and body_orientation != "Vertical":
            # Push-up logic
            if smoothed_angle > 150:
                self.stage = "up"
            if smoothed_angle < 100 and self.stage == "up":
                self.stage = "down"
                self.count += 1
        else:
            # Reset stage if conditions not met
            if smoothed_angle > 150:
                self.stage = "up"
        
        return self.count

# =========================
# Visualizer Developer
# =========================
class Visualizer:
    @staticmethod
    def display_info(frame, pushup_count, angle=None, stage=None, hand_ratio=None, body_orientation=None, hand_ratio_threshold=1.8):
        # Display wide push-up count
        cv2.putText(frame, f'Wide Push-Ups: {pushup_count}', (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Display hand-to-shoulder ratio status
        if hand_ratio is not None:
            if hand_ratio > hand_ratio_threshold:
                color = (0, 255, 0)  # Green - wide enough
                status = "WIDE"
            else:
                color = (0, 0, 255)  # Red - too narrow
                status = "NARROW"
            
            cv2.putText(frame, f'Hand Position: {status}', (50, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            cv2.putText(frame, f'Ratio: {hand_ratio:.2f}x', (50, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, 'Hands: Not detected', (50, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        
        # Display body orientation
        if body_orientation:
            if body_orientation == "Vertical":
                color = (0, 0, 255)  # Red - vertical (no counting)
                status = "VERTICAL (NO COUNT)"
            else:
                color = (0, 255, 0)  # Green - horizontal/diagonal
                status = f"{body_orientation.upper()}"
            
            cv2.putText(frame, f'Body: {status}', (50, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, 'Body: Not detected', (50, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        
        # Display current angle if available
        if angle is not None:
            cv2.putText(frame, f'Elbow Angle: {angle:.1f}°', (50, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, 'Elbow Angle: Not detected', (50, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        
        # Display current stage if available
        if stage is not None:
            color = (0, 255, 0) if stage == "up" else (0, 0, 255)
            cv2.putText(frame, f'Stage: {stage}', (50, 210),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, 'Stage: Waiting...', (50, 210),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        
        # Display threshold info
        cv2.putText(frame, f'Min Ratio: {hand_ratio_threshold}x', (50, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        
        return frame

# =========================
# Main App Integrator
# =========================
class PushUpApp:
    def __init__(self, source, output_file=None):
        self.camera = CameraHandler(source, output_file)
        self.pose_detector = PoseDetector()
        self.angle_finder = AngleFinder()
        self.pushup_counter = PushUpCounter()
        self.visualizer = Visualizer()
    
    def run(self):
        print("\n=== Wide Push-Up Tracker Started ===")
        print("Press 'q' to quit\n")
        
        try:
            while True:
                frame = self.camera.get_frame()
                if frame is None:
                    break
                
                # Detect pose with YOLO
                results = self.pose_detector.detect(frame)
                
                # Get keypoints
                keypoints = self.pose_detector.get_keypoints(results, frame.shape)
                
                elbow_angle = None
                pushups = self.pushup_counter.count
                hand_ratio = None
                body_orientation = "Unknown"
                
                if keypoints:
                    # Extract points for right arm
                    shoulder = keypoints.get('right_shoulder')
                    elbow = keypoints.get('right_elbow')
                    wrist = keypoints.get('right_wrist')
                    
                    # If right arm not detected, try left arm
                    if not all([shoulder, elbow, wrist]):
                        shoulder = keypoints.get('left_shoulder')
                        elbow = keypoints.get('left_elbow')
                        wrist = keypoints.get('left_wrist')
                    
                    # Calculate elbow angle if all points are available
                    if shoulder and elbow and wrist:
                        shoulder_pt = [shoulder['x'], shoulder['y']]
                        elbow_pt = [elbow['x'], elbow['y']]
                        wrist_pt = [wrist['x'], wrist['y']]
                        
                        elbow_angle = self.angle_finder.calculate_angle(shoulder_pt, elbow_pt, wrist_pt)
                    
                    # Calculate hand-to-shoulder ratio
                    hand_ratio = self.pose_detector.get_hand_to_shoulder_ratio(keypoints)
                    
                    # Get body orientation
                    body_orientation = self.pose_detector.get_body_orientation(keypoints)
                    
                    # Update push-up counter (only counts when hands are wider than shoulders AND not vertical)
                    pushups = self.pushup_counter.update(elbow_angle, hand_ratio, body_orientation)
                    
                    # Draw arm landmarks only
                    frame = self.pose_detector.draw_arm_landmarks(frame, keypoints)
                
                # Resize frame to make window smaller
                frame = cv2.resize(frame, (640, 480))
                
                # Display information
                frame = self.visualizer.display_info(
                    frame, 
                    pushups, 
                    elbow_angle, 
                    self.pushup_counter.stage,
                    hand_ratio,
                    body_orientation,
                    self.pushup_counter.hand_ratio_threshold
                )
                
                # Write frame to output file if specified
                if self.camera.output_file:
                    # Write original size frame for better quality
                    output_frame = cv2.resize(frame, self.camera.frame_size) if self.camera.frame_size else frame
                    self.camera.write_frame(output_frame)
                
                # Show frame
                cv2.imshow("Wide Arm Push-Up Tracker", frame)
                
                # Break on 'q' press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            self.camera.release()
            cv2.destroyAllWindows()
            print(f"\n=== Session Complete ===")
            print(f"Total Wide Push-Ups: {self.pushup_counter.count}")
            if self.camera.output_file:
                print(f"Video saved: {self.camera.output_file}")

# =========================
# Usage Example
# =========================
def get_user_choice():
    print("=" * 50)
    print("WIDE ARM PUSH-UP TRACKER")
    print("=" * 50)
    print("\nChoose input source:")
    print("1. Webcam")
    print("2. Video file")
    
    while True:
        choice = input("\nEnter your choice (1 or 2): ").strip()
        
        if choice == "1":
            source = 0  # Webcam ID 0
            break
        elif choice == "2":
            video_path = input("Enter video file path: ").strip()
            if os.path.exists(video_path):
                source = video_path
                break
            else:
                print(f"Error: File '{video_path}' not found. Please try again.")
        else:
            print("Invalid choice. Please enter 1 or 2.")
    
    # Ask if user wants to save output video
    save_video = input("\nSave output video? (y/n): ").strip().lower()
    output_file = None
    if save_video == 'y':
        output_file = f"pushup_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
        print(f"Output will be saved as: {output_file}")
    
    return source, output_file

if __name__ == "__main__":
    try:
        source, output_file = get_user_choice()
        app = PushUpApp(source, output_file)
        app.run()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user.")
    except Exception as e:
        print(f"\nError: {e}")
        print("Please ensure you have installed required packages:")
        print("  pip install opencv-python numpy ultralytics")