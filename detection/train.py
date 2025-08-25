from ultralytics import YOLO

def continue_training():
    # Load your best YOLOv11m model so far
    model = YOLO(r"C:\Users\21653\Desktop\bigeek\training_results_yolov11_continue\yolov11m_finetune\weights\best.pt")

    # Continue training
    model.train(
        data=r"C:\Users\21653\Desktop\bigeek\Dataset\data.yaml",  # Dataset YAML
        epochs=50,                         # Short continuation
        batch=4,                           # Keep small for memory safety
        imgsz=768,                         # High res for small object detection
        device=0,                          # GPU ID
        workers=0,                         # Windows-safe
        project=r"C:\Users\21653\Desktop\bigeek\training_results_yolov11_continue",
        name="yolov11m_finetune",           # New run name
        half=False,                         # FP16 disabled for stability
        patience=10,                        # Early stop if no improvement
        optimizer="AdamW",                  # Stable optimizer
        lr0=5e-4,                           # Lower LR for fine-tuning
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=2,
        dropout=0.05,                       # Reduce overfitting
        weight_decay=0.0005,
        augment=True,
        mosaic=0.7,                         # Less mosaic for stability
        mixup=0.1,
        copy_paste=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.6,
        shear=0.0,
        perspective=0.0,
        degrees=0.0,
        resume=True,                       # False because starting from best.pt
        plots=True,
        verbose=True
    )

if __name__ == "__main__":
    continue_training()
