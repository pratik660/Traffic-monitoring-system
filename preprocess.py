import cv2

def preprocess_frame(frame):
    """
    Input: BGR color frame (numpy array)
    Output: preprocessed grayscale image suitable for background subtraction
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    # CLAHE for contrast improvement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(blurred)
    return enhanced
