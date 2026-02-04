import cv2
import numpy as np


def preprocess_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, binary_img = cv2.threshold(img, 150, 255, cv2.THRESH_BINARY_INV)
    denoised_img = cv2.fastNlMeansDenoising(binary_img, None, 30, 7, 21)
    resized_img = cv2.resize(denoised_img, (500, 500))
    return resized_img
