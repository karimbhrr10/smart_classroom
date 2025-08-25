from ultralytics import YOLO
import os

def train_model():
    # Dataset path
    dataset_path = r"C:\Users\21653\Desktop\bigeek\emotion dataset\classification_dataset"

    # Load pretrained YOLOv11m classification model
    model = YOLO(r"C:\Users\21653\Desktop\bigeek\emotion dataset\emotion_classification_yolov11m\weights\last.pt")

    # Train configuration
    model.train(
        data=dataset_path,      # Path to dataset root
        epochs=100,              # Train longer for high accuracy
        imgsz=224,              # Standard size for classification
        batch=4,                # Small batch size for low VRAM
        lr0=0.0003,              # Lower LR for stable learning
        patience=12,            # Early stop if no improvement
        dropout=0.05,           # Low dropout since dataset is big
        weight_decay=0.0001,    # Regularization
        optimizer='Adam',       # Adam optimizer for stability
        device=0,    
        resume=True,           # GPU index (use 'cpu' if no GPU)          # Enable data augmentation
        project=r"C:\Users\21653\Desktop\bigeek\emotion dataset",
        name="emotion_classification_yolov11m2",
        verbose=True
    )

if __name__ == "__main__":
    train_model()
