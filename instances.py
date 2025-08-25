
import os
from collections import defaultdict

# Base dataset path
base_path = r"C:\Users\21653\Desktop\bigeek\Dataset"

# Folders to check
splits = ['train', 'valid', 'test']

# Class instance counter
class_counts = defaultdict(int)

# Process each split
for split in splits:
    label_dir = os.path.join(base_path, split, 'labels')
    
    if not os.path.exists(label_dir):
        print(f" Labels folder not found: {label_dir}")
        continue

    for filename in os.listdir(label_dir):
        if filename.endswith(".txt"):
            file_path = os.path.join(label_dir, filename)
            with open(file_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts and parts[0].isdigit():
                        class_id = int(parts[0])
                        class_counts[class_id] += 1

# Display results
print(" Instance counts per class ID:")
for class_id, count in sorted(class_counts.items()):
    print(f"Class {class_id}: {count} instances")
