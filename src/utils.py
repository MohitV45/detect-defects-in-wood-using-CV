# src/utils.py
import cv2
import os

def show_and_save(title, image, output_path):
    """Display and save image to outputs/"""
    cv2.imshow(title, image)
    cv2.imwrite(output_path, image)
    print(f"[INFO] Saved output to: {output_path}")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
