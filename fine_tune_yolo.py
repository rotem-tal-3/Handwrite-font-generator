from ultralytics import YOLO
import os
import cv2
import char_detection


model = YOLO(r'runs/detect/yolo_characters/weights/best.pt')

# model.train(data='hebrew.yaml', epochs=20, imgsz=640, batch=3, workers=2,
#             name='yolo_characters', device='cpu', freeze=10)

cur_dir = 'val'
for i, im in enumerate(os.listdir(cur_dir)):
    src = os.sep.join([cur_dir, im])
    img = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    results = model(src, conf=0.2)[0]
    char_detection.segment_image(img, True)
    for box in results.boxes.xyxy:
        x1, y1, x2, y2 = map(int, box.tolist())
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Boxes Only", img)
    cv2.waitKey(0)
