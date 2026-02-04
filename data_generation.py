import os
import cv2
from char_detection import segment_image


def folds(cur):
    im_f, lab_f = os.sep.join(['dataset', 'images', cur]), os.sep.join(['dataset', 'labels', cur])
    os.makedirs(im_f, exist_ok=True)
    os.makedirs(lab_f, exist_ok=True)
    return im_f, lab_f


num_files = 60
c_dir = 'train'
im_fold, label_fold = folds(c_dir)


for i, im in enumerate(os.listdir('raw')):
    if i == int(num_files * .75):
        im_fold, label_fold = folds('val')
    img = cv2.imread(os.sep.join(['raw', im]), cv2.IMREAD_GRAYSCALE)
    print(img.shape)
    H, W = img.shape
    name = f"sample{i + 1}"
    cv2.imwrite(os.sep.join([im_fold, name + ".jpg"]), img)
    boxes = segment_image(img)
    with open(os.sep.join([label_fold, name + '.txt']), "w") as f:
        for (x, y, w, h, _) in boxes:
            cx = (x + w / 2) / W
            cy = (y + h / 2) / H
            nw = w / W
            nh = h / H
            f.write(f"0 {cx} {cy} {nw} {nh}\n")

if __name__ == '__main__':
    ...
    # image_path = 'text.jpg'
    # image = cv2.imread(image_path)
    # image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # extracted_text = pytesseract.image_to_string(image_rgb, lang='heb')
    #
    # print(" Extracted Text:\n")
    # print(extracted_text)