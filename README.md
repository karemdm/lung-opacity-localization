# lung-opacity-localization

Research code for **localizing lung opacities in chest X-rays** (COVID-19 pneumonia) with object detectors, a box-fusion ensemble and CNN image classifiers.
The pipeline converts DICOM studies into 640 × 640 images, trains **YOLOv5** and **YOLOX** detectors, merges their boxes with **Weighted Boxes Fusion (WBF)**, and trains **binary CNN classifiers** (EfficientNet, DenseNet, Inception, MobileNet, ResNet, VGG, Xception) to separate positive from negative images.

> The code is a set of Jupyter notebooks written for experiments. It is not a packaged tool, and the notebooks are meant to be run in order, as described below.

## Pipeline

```mermaid
flowchart LR
    A["DICOM studies"] --> B["1_Dataset<br/>640×640 images + CSV with boxes"]
    B --> C["Detector/YoloV5"]
    B --> D["Detector/YoloX"]
    C --> E["Detector/Ensemble (WBF)"]
    D --> E
    E --> F["mAP evaluation"]
    B --> G["Classifier<br/>(binary CNNs)"]
    G --> H["Predictions / metrics"]
```

### 1. Dataset preparation (`1_Dataset/`)

| Notebook | What it does |
|---|---|
| `resize_preproc.ipynb` | Reads the DICOM files with `pydicom`, applies the VOI LUT, equalizes the histogram and resizes the images to 640 px (original and pre-processed versions). |
| `Gerar_CSV_Completo_ImOriginalReduzida.ipynb` | Builds a CSV with one row per bounding box, holding the box coordinates in both the original and the resized image, and removes positive studies with no radiologist boxes. |
| `CSV_Files/CSV_CasosSemBBRemovidos.csv` | The resulting CSV, with study-level labels (*negative / typical / indeterminate / atypical*) and box coordinates. |

### 2. Detectors (`Detector/`)

| Folder / notebook | What it does |
|---|---|
| `YoloV5/1_Divide_Dados_Train_Test/` | Splits the data into train / validation / test sets and writes YOLO-format labels. |
| `YoloV5/YoloV5_Train_Test.ipynb` | Clones Ultralytics YOLOv5 and trains / validates / runs inference (YOLOv5 s/m/l/x and P6 variants, 640 px). |
| `YoloV5/GerarLabels.ipynb` | Converts ground truth and predictions to the format used for evaluation. |
| `YoloV5/coco128_modified.yaml` | Dataset configuration (classes `covid`, `normal`). |
| `YoloX/1_Dados/` | Splits the classes and converts the boxes to Pascal VOC XML. |
| `YoloX/1_*.ipynb` | Create the VOC folder structure expected by YOLOX (`1_1_*` also starts a YOLOX-S training run). |
| `YoloX/2_YoloX_PosCriacaoConjTrain*.ipynb`, `YoloX_DatasetOriginal_Covid.ipynb` | Train, evaluate and test YOLOX-S (VOC experiment, FP16). |
| `YoloX/demo.py` | YOLOX inference script used by the notebooks (third-party, see *Credits*). |
| `NMS_Others.ipynb` | Compares NMS, Soft-NMS and WBF with the `ensemble-boxes` library (`iou_thr=0.5`, model weights `[2, 1]`). |
| `Ensemble/EnsembleModel.ipynb` | Fuses YOLOv5 and YOLOX predictions with WBF (`iou_thr=0.4`, model weights `[2, 1]`). |
| `Ensemble/Test_Evaluation.ipynb` | Converts the boxes to VOC coordinates and computes mAP on the test set. |

### 3. Classifiers (`Classifier/`)

| Notebook | What it does |
|---|---|
| `Class_CNN_binary_from_csv.ipynb`, `Class_CNN_binary_moreCNN.ipynb`, `Class_binary_AllCnn.ipynb` | Train binary classifiers with Keras/TensorFlow on top of ImageNet backbones (EfficientNet B0–B7, DenseNet, InceptionV3, MobileNet, ResNet50V2, VGG, Xception). |
| `Pred_CNN_binary_*.ipynb` | Load the trained models and compute predictions and metrics (`scikit-learn`). |
| `Class_CNN_binary_moreCNN.py` | Script version of the training notebook. |

## Installation

Requires Python 3.8+ and an NVIDIA GPU for training.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
pip install jupyter
```

YOLOv5 and YOLOX are cloned and installed from inside their notebooks (the YOLOX notebooks clone the [Roboflow fork](https://github.com/roboflow-ai/YOLOX) of YOLOX). Several notebooks were written for Google Colab (`/content/...` paths, Colab links in the first cell).

## Data

The images are **not** included in this repository. The CSV labels and DICOM study IDs follow the public Kaggle chest X-ray COVID-19 detection data. Download the data yourself and accept its terms of use (competition rules) before running the notebooks; `1_Dataset/CSV_Files/CSV_CasosSemBBRemovidos.csv` is derived from those labels and is subject to the same terms.

## Running the notebooks

- File paths in the notebooks are relative to the repository root (`./1_Dataset/...`, `./Detector/...`). Paths that point outside the repository (for example `./DatasetKaggleCovid/...`) refer to the downloaded dataset; adjust them to where you saved it.
- Some notebooks still refer to each other's output files by their original names; check the input paths at the top of each notebook before running it.
- Saved cell outputs come from the original experiments and are kept for reference.

## Credits and license

- `Detector/YoloX/demo.py` comes from [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Copyright (c) Megvii, Inc. and its affiliates, licensed under the [Apache License 2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE); it keeps its original copyright header. YOLOX itself (and the Roboflow fork) is cloned at run time and is not distributed here.
- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) (AGPL-3.0) is cloned at run time and is not distributed here.
- WBF implementation: [ZFTurbo/Weighted-Boxes-Fusion](https://github.com/ZFTurbo/Weighted-Boxes-Fusion) (`ensemble-boxes`, MIT).
- The image resize helper is adapted from a public Kaggle notebook by xhlulu (credited in the code).

The code in this repository is released under the [MIT License](LICENSE). Third-party files keep their original licenses.

This is research code and is **not** a medical device: it has not been clinically validated and must not be used for diagnosis or any clinical decision.
