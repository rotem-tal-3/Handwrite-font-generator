import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from shapely.geometry import Polygon
from paddleocr import PaddleOCR
import json

IMG_PATH = "text.jpg"
OUT_VIS = "chars_overlay.png"
OUT_JSON = "char_boxes.json"
ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False,
                use_textline_orientation=False, lang="en", device="cpu")
img = cv2.imread(IMG_PATH)
H, W = img.shape[:2]

# Run detector
det_results = ocr.predict(IMG_PATH)
print(type(det_results[0]))

print(det_results[0])
# det_results is [[ [points, score], ... ]]
polys = []
if det_results and len(det_results[0]) > 0:
    for box, score in det_results[0]:
        if score < 0.35:  # detection threshold
            continue
        pts = np.array(box, dtype=np.float32)  # 4x2
        polys.append((pts, float(score)))

def four_point_warp(src_img, pts, pad=2):
    # order points as tl,tr,br,bl by sum/diff heuristic
    rect = np.zeros((4,2), dtype=np.float32)
    s = pts.sum(axis=1); d = np.diff(pts, axis=1).ravel()
    rect[0] = pts[np.argmin(s)]  # tl
    rect[2] = pts[np.argmax(s)]  # br
    rect[1] = pts[np.argmin(d)]  # tr
    rect[3] = pts[np.argmax(d)]  # bl
    (tl,tr,br,bl) = rect

    wA = np.linalg.norm(br - bl); wB = np.linalg.norm(tr - tl)
    hA = np.linalg.norm(tr - br); hB = np.linalg.norm(tl - bl)
    w = int(max(wA, wB)); h = int(max(hA, hB))
    w = max(8, w); h = max(8, h)
    dst = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(src_img, M, (w, h))
    # slight padding to keep border chars intact
    warped = cv2.copyMakeBorder(warped, pad,pad,pad,pad, cv2.BORDER_CONSTANT, value=(255,255,255))
    return warped, M

def invert_transform(M):
    return np.linalg.inv(M)

def local_binarize(word_bgr):
    gray = cv2.cvtColor(word_bgr, cv2.COLOR_BGR2GRAY)
    # smoothing helps separate strokes
    blur = cv2.bilateralFilter(gray, 5, 25, 25)
    bin_im = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 21, 12)
    return bin_im

def split_characters(bin_im):
    # Remove small noise
    bin_im = cv2.morphologyEx(bin_im, cv2.MORPH_OPEN, np.ones((2,2), np.uint8), iterations=1)

    # Projection profile along x
    col_sum = bin_im.sum(axis=0)
    # Normalize and smooth
    prof = cv2.GaussianBlur(col_sum.astype(np.float32), (0,0), sigmaX=3)
    prof /= (prof.max() + 1e-6)

    # Find candidate cut valleys between peaks
    # A crude derivative-based valley finder:
    d = np.gradient(prof)
    zero_crossings = np.where(np.diff(np.sign(d)) > 0)[0]  # minima indices
    # Filter valleys by depth
    cuts = []
    for idx in zero_crossings:
        left = max(0, idx-4); right = min(len(prof)-1, idx+4)
        depth = 1.0 - prof[idx]
        if depth > 0.35:  # lower => fewer cuts, raise => more cuts
            cuts.append(idx)

    # Build segments from cuts
    segments = []
    if len(cuts) == 0:
        segments = [(0, bin_im.shape[1]-1)]
    else:
        prev = 0
        for c in cuts:
            segments.append((prev, max(prev, c)))
            prev = c+1
        segments.append((prev, bin_im.shape[1]-1))

    # Refine each segment via connected components to split touching glyphs
    char_boxes = []
    for (x0,x1) in segments:
        wseg = bin_im[:, x0:x1+1]
        if wseg.size == 0:
            continue
        # Watershed refinement in segment if one blob spans tall region
        dist = cv2.distanceTransform(wseg, cv2.DIST_L2, 5)
        dist = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
        _, sure_fg = cv2.threshold((dist*255).astype('uint8'), 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        sure_bg = cv2.dilate(wseg, np.ones((3,3), np.uint8), iterations=1)
        unknown = cv2.subtract(sure_bg, sure_fg)
        num, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        # Need 3-channel for watershed
        ws_in = cv2.cvtColor(wseg, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(ws_in, markers)
        seg = (markers > 1).astype('uint8') * 255

        num2, labels2, stats2, _ = cv2.connectedComponentsWithStats(seg, connectivity=8)
        for i in range(1, num2):
            x,y,w,h,area = stats2[i]
            if area < 8:
                continue
            ar = w / (h+1e-6)
            if h < 6 or w < 2:
                continue
            if ar > 3.5 and h < 12:  # likely punctuation/line noise
                continue
            char_boxes.append((x0+x, y, w, h))
    return char_boxes

all_char_boxes = []  # list of dicts with page coords
overlay = img.copy()

for pts, score in polys:
    # Skip invalid tiny polygons
    poly = Polygon(pts)
    if poly.area < 80:
        continue

    word_warp, M = four_point_warp(img, pts)
    Minv = invert_transform(M)

    bin_im = local_binarize(word_warp)
    chars_local = split_characters(bin_im)

    # Map local boxes back to page coordinates
    for (x,y,w,h) in chars_local:
        # 4 corners in local (word) coords
        local_corners = np.float32([
            [x, y], [x+w, y], [x+w, y+h], [x, y+h]
        ])
        # need to undo padding-aware warp: Minv maps word plane to page
        ones = np.ones((4,1), dtype=np.float32)
        homo = np.hstack([local_corners, ones])
        page_pts = (Minv @ homo.T).T
        page_pts = page_pts[:, :2] / page_pts[:, 2:3]

        # Use axis-aligned bbox for output (you can keep the quadrilateral if you prefer)
        px, py, pw, ph = cv2.boundingRect(page_pts.astype(np.float32))
        # sanity filters w.r.t page
        if pw*ph < 20 or pw > 0.15*W or ph > 0.3*H:
            continue

        all_char_boxes.append({"x": int(px), "y": int(py), "w": int(pw), "h": int(ph)})
        plt.imshow(img[py:py+ph,px:px+pw])
        plt.show()
        cv2.rectangle(overlay, (px,py), (px+pw, py+ph), (0,255,0), 2)
#
# # Save results
# cv2.imwrite(OUT_VIS, overlay)
# with open(OUT_JSON, "w") as f:
#     json.dump({
#         "image_size": [W, H],
#         "n_char_boxes": len(all_char_boxes),
#         "char_boxes": all_char_boxes
#     }, f, indent=2)

print(f"Detected {len(polys)} word/line regions; produced {len(all_char_boxes)} character boxes.")
print(f"Saved {OUT_VIS} and {OUT_JSON}")