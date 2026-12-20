"""
CSC 126 - Graphics and Visual Computing | Final Project
Alphabet Sign Language Detection with YOLOv8

Members : Grace V. Dailo, Jhon Paul P. Duro
Dataset : Alphabet Sign Language Image Dataset (Roboflow 100), CC BY 4.0
          https://universe.roboflow.com/roboflow-100/sign-language-sokdr
          (own version: forked, preprocessing + augmentation x3, YOLOv8 format)

Usage (Google Colab or local machine with a GPU):
    pip install ultralytics roboflow

    python sign_language_yolov8.py train                      # download data + train + evaluate
    python sign_language_yolov8.py evaluate --weights best.pt # metrics on the test set
    python sign_language_yolov8.py predict  --weights best.pt --source my_tests/images
    python sign_language_yolov8.py predict  --weights best.pt --source demo.mp4

Set your Roboflow key as an environment variable instead of typing it in code:
    export ROBOFLOW_API_KEY="your_key"
"""

import argparse
import os

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

from ultralytics import YOLO

# Configuration
WORKSPACE = "gracedailo2006-gmail-com"   # Roboflow workspace ID
PROJECT = "sign-language-sokdr-hfmhe"    # Roboflow project ID
VERSION = 2                              # our own dataset version (3x augmentation)

MODEL_VARIANT = "yolov8s.pt"             # n / s / m / l / x ; "s" balances speed and accuracy
EPOCHS = 30                              # required range: 20-50
IMG_SIZE = 640
BATCH = 16

# 1. Dataset
def download_dataset():
    """Download our Roboflow dataset version in YOLOv8 format; return path to data.yaml."""
    from roboflow import Roboflow

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set the ROBOFLOW_API_KEY environment variable first.")

    rf = Roboflow(api_key=api_key)
    dataset = rf.workspace(WORKSPACE).project(PROJECT).version(VERSION).download("yolov8")
    return os.path.join(dataset.location, "data.yaml")


# 2. Training
def train(data_yaml):
    """Fine-tune a pretrained YOLOv8 model; return the path to best.pt."""
    model = YOLO(MODEL_VARIANT)  # pretrained COCO weights
    results = model.train(
        data=data_yaml,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=0,        # GPU; use "cpu" if no GPU is available (much slower)
        patience=20,     # early stopping
        fliplr=0.0,      # no horizontal flip: a mirrored hand can look like another sign
        flipud=0.0,
        name="sign_language_yolov8s",
        seed=42,
    )
    best = os.path.join(str(results.save_dir), "weights", "best.pt")
    print("Best weights:", best)
    return best


# 3. Evaluation (precision, recall, mAP50, speed)
def evaluate(weights, data_yaml, split="test"):
    """Validate the trained weights on the unseen test split and print the key metrics."""
    model = YOLO(weights)
    metrics = model.val(data=data_yaml, split=split, plots=True)

    print(f"Precision (mean): {metrics.box.mp:.3f}")
    print(f"Recall    (mean): {metrics.box.mr:.3f}")
    print(f"mAP50           : {metrics.box.map50:.3f}")
    print(f"mAP50-95        : {metrics.box.map:.3f}")
    print("Speed (ms/img)  :", metrics.speed)  # preprocess / inference / postprocess

    # Weakest classes, useful for discussing model limitations
    names = [model.names[i] for i in metrics.box.ap_class_index]
    ranked = sorted(zip(names, metrics.box.ap50), key=lambda t: t[1])
    print("Lowest mAP50 classes :", [(n, round(float(s), 3)) for n, s in ranked[:5]])
    print("Highest mAP50 classes:", [(n, round(float(s), 3)) for n, s in ranked[-5:]])
    return metrics


# 4. Inference on new, student-captured images or video
def predict(weights, source, conf=0.25):
    """Run the trained model on an image, a folder of images, or a video file.

    Annotated outputs are saved under runs/detect/predict*/ .
    """
    model = YOLO(weights)
    results = model.predict(source=source, conf=conf, save=True)

    for r in results:
        print(os.path.basename(r.path))
        if len(r.boxes) == 0:
            print("   no detection (missed)")
        for box in r.boxes:
            print(f"   letter: {model.names[int(box.cls)]}   confidence: {float(box.conf):.2f}")
    return results


# Command line entry point
def main():
    parser = argparse.ArgumentParser(description="Sign language detection with YOLOv8")
    parser.add_argument("mode", choices=["train", "evaluate", "predict"])
    parser.add_argument("--weights", default="best.pt", help="trained weights (evaluate/predict)")
    parser.add_argument("--data", default=None, help="path to data.yaml (evaluate)")
    parser.add_argument("--source", default="my_tests/images", help="image, folder or video (predict)")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold (predict)")
    args = parser.parse_args()

    if args.mode == "train":
        data_yaml = download_dataset()
        best = train(data_yaml)
        evaluate(best, data_yaml)
    elif args.mode == "evaluate":
        evaluate(args.weights, args.data or download_dataset())
    else:
        predict(args.weights, args.source, args.conf)


if __name__ == "__main__":
    main()
