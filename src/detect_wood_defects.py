# src/detect_wood_defects.py
import cv2
import numpy as np
import os
from utils import show_and_save

# Paths
input_folder = "../images/"
output_folder = "../outputs/"

os.makedirs(output_folder, exist_ok=True)

for file_name in os.listdir(input_folder):
    if not file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    image_path = os.path.join(input_folder, file_name)
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. Blur to reduce wood grain noise
    blur = cv2.GaussianBlur(gray, (7, 7), 0)  # bigger kernel

    # 2. Adaptive Thresholding (handles uneven lighting)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 51, 10
    )

    # 3. Morphological filtering
    kernel = np.ones((5, 5), np.uint8)  # bigger kernel
    clean = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel, iterations=1)

    # 4. Find contours
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    defect_count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:  # reduce filtering for big defects
            defect_count += 1
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 3)

    print(f"[INFO] {file_name}: Detected {defect_count} defects")

    output_path = os.path.join(output_folder, f"defects_{file_name}")
    show_and_save(f"Defects in {file_name}", image, output_path)
