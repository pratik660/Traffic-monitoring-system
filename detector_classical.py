import cv2
import numpy as np

class ClassicalDetector:
    def __init__(self, min_area=500, history=500, varThreshold=50, detectShadows=True):
        self.backSub = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=varThreshold, detectShadows=detectShadows)
        self.min_area = min_area

    def detect(self, frame_gray):
        """
        frame_gray: single-channel preprocessed frame
        returns: detections list of (x,y,w,h) and binary mask
        """
        fgmask = self.backSub.apply(frame_gray)
        # Remove shadows (MOG2 uses 127 for shadows)
        _, fgmask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
        # Morphological operations to clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel, iterations=1)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_DILATE, kernel, iterations=2)
        # find contours
        contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x,y,w,h = cv2.boundingRect(cnt)
            detections.append((x,y,w,h))
        return detections, fgmask
