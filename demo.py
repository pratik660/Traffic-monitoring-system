import cv2
import time
import imutils
from src.preprocess import preprocess_frame
from src.detector_classical import ClassicalDetector
from src.tracker import CentroidTracker

# ------------------------------
# Step 1: Read video path from text file
# ------------------------------
try:
    with open("datavideosvideo_path.txt", "r") as f:
        VIDEO_PATH = f.readline().strip().replace('"', '')
except FileNotFoundError:
    print("❌ video_path.txt not found. Using webcam instead.")
    VIDEO_PATH = 0

print(f"🎬 Using video: {VIDEO_PATH}")

# ------------------------------
# Step 2: Initialize components
# ------------------------------
detector = ClassicalDetector(min_area=800)
tracker = CentroidTracker()
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Could not open video or webcam.")
    exit()

# For FPS calculation
fps = cap.get(cv2.CAP_PROP_FPS) or 30
prev_time = 0

# Line position for counting
line_y = 350
vehicle_count = 0
object_directions = {}  # to track movement per ID

print("🚗 Press 'q' to quit the video window.")

# ------------------------------
# Step 3: Main loop
# ------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("✅ End of video.")
        break

    # Resize for performance
    frame = imutils.resize(frame, width=800)

    # Preprocess (grayscale + blur + CLAHE)
    gray = preprocess_frame(frame)

    # Detect moving vehicles using background subtraction
    detections, mask = detector.detect(gray)

    # Update tracker with current detections
    objects = tracker.update(detections)

    # Draw the detection boxes
    for (x, y, w, h) in detections:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

    # Draw and track centroids
    for objectID, centroid in objects.items():
        cx, cy = centroid
        cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
        cv2.putText(frame, f"ID {objectID}", (cx - 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Direction tracking and counting
        previous_y = object_directions.get(objectID, cy)
        direction = cy - previous_y
        object_directions[objectID] = cy

        if direction > 0 and previous_y < line_y <= cy:
            vehicle_count += 1

    # Draw counting line
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0, 0, 255), 2)

    # Display count
    cv2.putText(frame, f"Count: {vehicle_count}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Calculate FPS
    curr_time = time.time()
    fps_display = int(1 / (curr_time - prev_time)) if prev_time else 0
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {fps_display}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Show windows
    cv2.imshow("Traffic Monitoring", frame)
    cv2.imshow("Mask", mask)

    # Quit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("👋 Exiting video window.")
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()

print(f"🚗 Total Vehicles Counted: {vehicle_count}")
