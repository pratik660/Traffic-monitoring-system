import cv2

def get_video_capture(path_or_idx=0):
    """
    Returns a cv2.VideoCapture object for given path or camera index.
    """
    cap = cv2.VideoCapture(path_or_idx)
    return cap
