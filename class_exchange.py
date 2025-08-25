import os

# Path to the label directory
labels_dir = r"C:\Users\21653\Downloads\aaaa.v1i.yolov11\train\labels"

# Target class to replace and new class ID
old_class_id = '2'
new_class_id = '0'

# Process each label file
for filename in os.listdir(labels_dir):
    if filename.endswith('.txt'):
        file_path = os.path.join(labels_dir, filename)

        with open(file_path, 'r') as f:
            lines = f.readlines()

        updated_lines = []
        for line in lines:
            parts = line.strip().split()
            if parts and parts[0] == old_class_id:
                parts[0] = new_class_id
            updated_lines.append(' '.join(parts) + '\n')

        with open(file_path, 'w') as f:
            f.writelines(updated_lines)

print(" Class 2 has been replaced with class 3 in all label files.")












