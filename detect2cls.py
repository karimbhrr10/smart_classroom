import os
import cv2

# Paths to your dataset
base_path = r"C:\Users\21653\Downloads\Student Behaviour Detection.v1i.yolov8"
splits = ["train", "valid", "test"]

# Mapping original YOLO class IDs to classification labels
# YOLO class 0 and 1 → attentive (0), class 2 and 3 → not_attentive (1)
yolo_to_classification = {
    1: "attentive",
    4: "attentive",
    6: "attentive",
    11: "attentive",
    7: "attentive",
    0: "not_attentive",
    5: "not_attentive",
    8: "not_attentive",
    9: "not_attentive",
    10: "not_attentive",
    3: "not_attentive"
}

# Output path for classification dataset
output_base = os.path.join(base_path, "classification_dataset")
os.makedirs(output_base, exist_ok=True)

for split in splits:
    print(f"Processing {split} split...")

    img_dir = os.path.join(base_path, split, "images")
    label_dir = os.path.join(base_path, split, "labels")

    # Create output directories
    for class_name in set(yolo_to_classification.values()):
        os.makedirs(os.path.join(output_base, split, class_name), exist_ok=True)

    for label_file in os.listdir(label_dir):
        if not label_file.endswith(".txt"):
            continue

        img_file = os.path.splitext(label_file)[0] + ".jpg"
        img_path = os.path.join(img_dir, img_file)
        label_path = os.path.join(label_dir, label_file)

        if not os.path.exists(img_path):
            print(f"Warning: Image {img_file} not found!")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read {img_path}")
            continue

        h, w = img.shape[:2]

        with open(label_path, "r") as f:
            for idx, line in enumerate(f):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                cls = int(parts[0])
                if cls not in yolo_to_classification:
                    continue

                target_class = yolo_to_classification[cls]

                x_center, y_center, bw, bh = map(float, parts[1:])

                # Convert YOLO format to pixel coordinates
                x1 = int((x_center - bw / 2) * w)
                y1 = int((y_center - bh / 2) * h)
                x2 = int((x_center + bw / 2) * w)
                y2 = int((y_center + bh / 2) * h)

                # Ensure coordinates are valid
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = img[y1:y2, x1:x2]

                out_name = os.path.join(
                    output_base,
                    split,
                    target_class,
                    f"{os.path.splitext(img_file)[0]}_{idx}.jpg"
                )
                cv2.imwrite(out_name, crop)

print("\n Classification dataset created at:")
print(output_base)
