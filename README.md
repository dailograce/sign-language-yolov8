# Alphabet Sign Language Detection with YOLOv8

**CSC 126 – Graphics and Visual Computing | Final Project**

Caraga State University, College of Computing and Information Sciences

**Members:** Grace V. Dailo, Jhon Paul P. Duro

**Project option:** Option 2 – Dataset from the class Google Sheet

**Video presentation:** (https://www.youtube.com/watch?v=M4e3oIRTUjI)

---

## Overview

This project trains a YOLOv8 object detection model to recognize the 26 letters of the sign language alphabet (A–Z) from hand images. The model was trained on Google Colab, evaluated on an unseen test set, and then tested on photos taken by the group.

## Dataset

| | |
|---|---|
| Name | Alphabet Sign Language Image Dataset (sign language) |
| Source | Roboflow Universe, Roboflow 100 |
| Link | https://universe.roboflow.com/roboflow-100/sign-language-sokdr |
| License | CC BY 4.0 |
| Task | Object detection (bounding boxes) |
| Classes | 26 (A to Z) |
| Original size | 720 images (504 train / 144 valid / 72 test, no preprocessing or augmentation) |

### Our dataset version (v2)

We forked the dataset into our own Roboflow workspace and generated our own version, then exported it in **YOLOv8 format**.

- **Preprocessing:** Auto-Orient, Resize to 640×640
- **Augmentation:** 
Rotation: Between -10° and +10°
Brightness: Between -15% and +15%
Exposure: Between -10% and +10%
Blur: Up to 2.5px
- **Multiplier:** 3x on the training set only
- **No flip augmentation:** a mirrored hand can look like a different sign.

| Split | Images |
|---|---|
| Train | 1,512 (504 × 3 augmentation) |
| Validation | 144 |
| Test | 72 |

Folder structure of the export:

```
sign-language-2/
├── data.yaml        # paths, number of classes (nc: 26), class names A-Z
├── train/
│   ├── images/
│   └── labels/      # one .txt per image: class x_center y_center width height (normalized)
├── valid/
└── test/
```

## Model and training

| Setting | Value |
|---|---|
| Model | YOLOv8s (pretrained `yolov8s.pt`) |
| Epochs | 30 |
| Image size | 640 |
| Batch size | 16 |
| Early stopping patience | 20 |
| Flip augmentation | off (`fliplr=0`, `flipud=0`) |
| Seed | 42 |
| Hardware | Google Colab GPU |

YOLOv8s was chosen because it is more accurate than the nano model but still light enough to train quickly on a free Colab GPU.

## Results

Final weights (`best.pt`) evaluated on the **test set** (72 images the model never saw):

| Metric | Score |
|---|---|
| Precision | 0.946 |
| Recall | 0.810 |
| mAP50 | 0.944 |
| mAP50-95 | 0.901 |

**Inference speed (per image):** 3.4 ms preprocessing, 7.0 ms inference, 2.3 ms postprocessing (about 12.7 ms total, roughly 79 images per second).

**Per class:** U, W, X, Y and Z reached 1.0 mAP50. The lowest were I (0.505), M (0.554), N (0.834), K (0.851) and V (0.917). Similar handshapes such as M and N are often confused. The test set has only a few images per class, so per-class scores are noisy.

## Testing on our own photos

We took 10 new photos ourselves (not from the dataset) and ran `best.pt` with a confidence threshold of 0.25.

| Photo | Signed letter | Predicted | Confidence | Correct? |
|---|---|---|---|---|
| 20261220_013700 | N | N | 0.84 | Y |
| 20261220_013753 | A | A | 0.94 | Y |
| 20261220_013801 | C | C | 0.84 | Y |
| 20261220_013833 | T | T | 0.37 | Y |
| 20261220_013848 | D | D | 0.33 | Y |
| 20261220_013918 | O | O | 0.96 | Y |
| 20261220_013929 | P | P | 0.84 | Y |
| 20261220_013953 | D | D | 0.66 | Y |
| 20261220_014011 | F | F | 0.94 | Y |
| 20261220_014023 | P | P | 0.93 | Y |

## Limitations

- Training images are close-up hands, so the model works best on close, centered hands with a plain background and may fail when the hand is far away or the background is busy.
- Similar handshapes (for example M, N, A, E, S, T) can be confused.
- The test set is small, so the scores are estimates.
- Only still images of one hand are handled. Letters that need motion, such as J and Z, are recognized from a static pose only.

## How to run

```bash
pip install ultralytics roboflow
export ROBOFLOW_API_KEY="your_key"      # do not commit your key

python sign_language_yolov8.py train                       # download data, train, evaluate
python sign_language_yolov8.py evaluate --weights best.pt  # metrics on the test set
python sign_language_yolov8.py predict --weights best.pt --source my_tests/images
```

The same workflow, with outputs, is in `sign_language_yolov8.ipynb` (open in Google Colab with a GPU runtime).

## Files

| File | Description |
|---|---|
| `sign_language_yolov8.py` | Clean script: training, evaluation, inference |
| `sign_language_yolov8.ipynb` | Colab notebook with outputs, graphs and test predictions |
| `best.pt` | Trained weights (add if allowed by file size) |

## Credits

- Dataset: *sign language* by Roboflow 100, Roboflow Universe, licensed under CC BY 4.0.
- Model: YOLOv8 by Ultralytics.
