import os

# Path to the labels directory
labels_dir = r"C:\Users\21653\Downloads\aaaa.v1i.yolov11\train\labels"

# Class ID to count
target_class_id = 0
count = 0

# Loop through all .txt label files
for filename in os.listdir(labels_dir):
    if filename.endswith(".txt"):
        file_path = os.path.join(labels_dir, filename)
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) > 0 and int(parts[0]) == target_class_id:
                    count += 1

print(f"Total instances of class {target_class_id} ('with-student') found: {count}")
