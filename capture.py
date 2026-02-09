# src/capture.py
import cv2

def get_video_capture(path_or_idx=0):
    cap = cv2.VideoCapture(path_or_idx)
    if not cap.isOpened():
        raise IOError(f"Cannot open {path_or_idx}")
    return cap

def frames_from_video(path, resize_width=None):
    cap = get_video_capture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if resize_width:
            import imutils
            frame = imutils.resize(frame, width=resize_width)
        yield frame, fps
    cap.release()
