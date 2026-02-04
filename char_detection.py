import cv2
import matplotlib.pyplot as plt
import numpy as np


def create_check(med_area, med_w, med_h):
    def check_if_letter(w, h, area, lowpass=0.3, highpass=3.5):
        return (lowpass * med_area < area < highpass * med_area
                and lowpass * med_w < w < highpass * med_w
                and lowpass * med_h < h < highpass * med_h)
    return check_if_letter


def segment_chars_in_word(img, offset, check_if_letter, morph_size=(1,1)):
    """
    Run local connected-components segmentation on a cropped 'word' image.
    """
    x_off, y_off, w_off, h_off = offset
    sub_img = img[y_off:y_off+h_off, x_off:x_off+w_off]
    # Adaptive threshold again, but with smaller window
    th = cv2.adaptiveThreshold(sub_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 15, 10)

    # Morph to close fine gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, morph_size)
    morph = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(morph, connectivity=8)
    stats = stats[1:]
    boxes = []
    for (x, y, w_box, h_box, area) in stats:
        if check_if_letter(w_box, h_box, area):
            boxes.append((x + x_off, y + y_off, w_box, h_box, area))
    return boxes


def plot_boxes(img, filtered, split=None):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(img, cmap='gray')
    for (x, y, w, h, _) in filtered:
        ax.add_patch(plt.Rectangle((x, y), w, h, edgecolor='lime', facecolor='none', linewidth=1))
    if split is None:
        plt.show()
        return
    for (x, y, w, h, _) in split:
        ax.add_patch(plt.Rectangle((x, y), w, h, edgecolor='red', facecolor='none', linewidth=1))
    plt.show()


def remove_overlap(boxes, iou_threshold=0.4):
    boxes_xyxy = np.array([[x, y, x+w, y+h, w*h] for (x, y, w, h, _) in boxes])
    keep = []
    for i in range(len(boxes_xyxy)):
        x1, y1, x2, y2, area_i = boxes_xyxy[i]
        keep_flag = True
        for j in range(len(boxes_xyxy)):
            if i == j: continue
            xx1 = max(x1, boxes_xyxy[j, 0])
            yy1 = max(y1, boxes_xyxy[j, 1])
            xx2 = min(x2, boxes_xyxy[j, 2])
            yy2 = min(y2, boxes_xyxy[j, 3])
            inter_w = max(0, xx2 - xx1)
            inter_h = max(0, yy2 - yy1)
            inter = inter_w * inter_h
            union = area_i + boxes_xyxy[j,4] - inter
            iou = inter / union if union > 0 else 0
            if iou > iou_threshold and boxes_xyxy[j,4] < area_i:
                keep_flag = False
                break
        if keep_flag:
            keep.append((int(x1), int(y1), int(x2-x1), int(y2-y1), int(area_i)))
    return keep


def segment_image(img, plot=False):
    th = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 27, 13)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    morph = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(morph, connectivity=8)
    stats = stats[1:]
    aspect = stats[:, cv2.CC_STAT_WIDTH] / stats[:, cv2.CC_STAT_HEIGHT]
    max_aspect = 20
    cond = np.logical_and(aspect < max_aspect, aspect > 1 / max_aspect)
    stats = stats[cond]
    cond = stats[:, cv2.CC_STAT_HEIGHT] < img.shape[0] * 0.1
    stats = stats[cond]
    cond = stats[:, cv2.CC_STAT_WIDTH] < img.shape[1] * 0.1
    stats = stats[cond]
    cond = stats[:, cv2.CC_STAT_AREA] > img.shape[0] * img.shape[1] * 0.00001
    stats = stats[cond]

    areas = stats[:, cv2.CC_STAT_AREA]
    widths = stats[:, cv2.CC_STAT_WIDTH]
    heights = stats[:, cv2.CC_STAT_HEIGHT]

    med_area = np.median(areas)
    med_w = np.median(widths)
    med_h = np.median(heights)
    check_if_letter = create_check(med_area, med_w, med_h)
    filtered = []
    split = []
    for (x, y, w, h, area) in stats:
        if check_if_letter(w, h, area):
            filtered.append((x, y, w, h, area))
        elif w > 2.5 * med_w and 0.3 * med_h < h < 3.5 * med_h:
            split.extend(segment_chars_in_word(img, (x, y, w, h), check_if_letter))
    boxes = remove_overlap(filtered + split)
    if plot:
        plot_boxes(img, boxes)
    return boxes

# import os
# cur_dir = 'val'
#
# for i, im in enumerate(os.listdir(cur_dir)):
#     img = cv2.imread(os.sep.join([cur_dir, im]), cv2.IMREAD_GRAYSCALE)
#     segment_image(img, True)
