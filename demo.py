import os
import cv2
import time
import imutils

from src.preprocess import preprocess_frame
from src.detector_classical import ClassicalDetector
from src.tracker import CentroidTracker

# ------------------------------
# Step 1: Read video path from text file
# ------------------------------
VIDEO_TXT = "data/videos/video_path.txt"

try:
    with open(VIDEO_TXT, "r") as f:
        VIDEO_PATH = f.readline().strip().replace('"', '')
except FileNotFoundError:
    print(f"❌ {VIDEO_TXT} not found. Using webcam instead.")
    VIDEO_PATH = 0

# Print and check existence
print(f"📁 Video path read: {VIDEO_PATH}")
print(f"📄 File exists? {os.path.exists(VIDEO_PATH) if isinstance(VIDEO_PATH, str) else False}")

print(f"🎬 Using video: {VIDEO_PATH}")

# ------------------------------
# Step 2: Initialize components
# ------------------------------
detector = ClassicalDetector(min_area=800)
tracker = CentroidTracker()

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Could not open video or webcam. Exiting.")
    exit()

# For FPS calculation
prev_time = 0

# Counting and tracking helpers
line_y = 350
vehicle_count = 0
object_directions = {}  # objectID -> last y
counted_ids = set()

# Prepare outputs folder
os.makedirs("outputs/logs", exist_ok=True)
pred_log_path = "outputs/logs/pred_counts.csv"

print("🚗 Press 'q' to quit the video window.")

# We'll write per-frame cumulative count (or you can change to per-frame new counts)
with open(pred_log_path, "w", newline="") as f_out:
    f_out.write("frame,pred_count\n")
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("✅ End of video.")
            break

        frame_id += 1
        frame = imutils.resize(frame, width=800)

        gray = preprocess_frame(frame)

        detections, mask = detector.detect(gray)
        objects = tracker.update(detections)

        # draw detections
        for (x,y,w,h) in detections:
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,255), 2)

        # track centroids and count
        for oid, centroid in objects.items():
            cx, cy = centroid
            cv2.circle(frame, (cx, cy), 4, (0,255,0), -1)
            cv2.putText(frame, f"ID {oid}", (cx-10, cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

            prev_y = object_directions.get(oid, cy)
            direction = cy - prev_y
            object_directions[oid] = cy

            # count when object moves downward across the line and wasn't counted before
            if direction > 0 and prev_y < line_y <= cy and oid not in counted_ids:
                vehicle_count += 1
                counted_ids.add(oid)

        # draw counting line & text
        cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0,0,255), 2)
        cv2.putText(frame, f"Count: {vehicle_count}", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        # FPS
        curr_time = time.time()
        fps_display = int(1 / (curr_time - prev_time)) if prev_time else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps_display}", (20,90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        # show windows
        cv2.imshow("Traffic Monitoring", frame)
        cv2.imshow("Mask", mask)

        # write cumulative count per frame
        f_out.write(f"{frame_id},{vehicle_count}\n")

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("👋 Exiting video window.")
            break

# cleanup
cap.release()
cv2.destroyAllWindows()
print(f"🚗 Total Vehicles Counted: {vehicle_count}")
print(f"✅ Predictions saved to {pred_log_path}")
