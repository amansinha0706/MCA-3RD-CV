# Project 22: Traffic Sign Recognition — HOG + SVM vs CNN

This is a complete starter implementation of the requested GTSRB project:
- preprocessing (32×32 resize + CLAHE contrast normalization)
- HOG + SVM
- HOG + KNN
- HOG + red/blue colour histograms + SVM
- CNN with training-time augmentation (rotation, colour jitter, translation/scale)
- confusion matrices, classification reports, training/prediction timing
- robustness experiments (blur, brightness shift, Gaussian noise)
- colour-threshold/contour candidate detection in road images
- Streamlit demo interface

## 1. Requirements

Recommended: Python 3.10 or 3.11. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux, activate with `source venv/bin/activate`.

## 2. Dataset

Download GTSRB from the official site:
https://benchmark.ini.rub.de/gtsrb_dataset.html

Unzip so that the training data is arranged in class folders:

```text
dataset/
  Train/
    00000/
      image1.ppm
    00001/
      image2.ppm
    ...
  Test/
    00000/
    00001/
    ...
```

The loader supports class-folder Test data. It also supports the official test layout when
`dataset/Test/GT-final_test.csv` is present and its CSV has `Filename` and `ClassId` columns.

If your downloaded archive has a different folder arrangement, move the class folders into
`dataset/Train` and `dataset/Test`. The project does not download the dataset automatically.

## 3. Train all models

From the project root:

```bash
python train.py
```

For a quick pipeline test with a cap of 100 images per class and 2 CNN epochs:

```bash
python train.py --limit 100 --epochs 2
```

The quick run is only for checking that the code executes; use the full dataset and more
epochs for final reported results.

## 4. Predict one cropped sign

```bash
python predict.py path/to/sign_image.png --model hog_colour_svm
python predict.py path/to/sign_image.png --model hog_svm
python predict.py path/to/sign_image.png --model hog_knn
python predict.py path/to/sign_image.png --model cnn
```

## 5. Detect candidate signs in a full road image

Put an image in `road_images/`, then:

```bash
python detect.py road_images/road.jpg
```

The annotated output is written to `results/detection_output.jpg`.

The detector uses red/blue colour masks and contour geometry. It is a classical candidate
proposal method, not a production-grade object detector. It can miss signs in poor lighting,
small scale, occlusion, or backgrounds with similar colours. The classifier is trained on
cropped GTSRB signs; road-scene crops may have a domain gap.

## 6. Start the Streamlit interface

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (normally http://localhost:8501).

## 7. Output files

After training, inspect:
- `models/*.joblib` — classical models
- `models/cnn.pth` — CNN checkpoint
- `results/model_comparison.csv` — accuracy and timing
- `results/*confusion_matrix.png` — confusion matrices
- `results/*report.txt` — precision, recall and F1
- `results/robustness_results.csv` and `robustness_comparison.png`
- `results/cnn_training_loss.png` and `cnn_validation_accuracy.png`

## Important notes for the report

- Do not claim a pre-set accuracy. Report the accuracy printed by your own test run.
- If there is no separate test set, the loader makes a stratified split from Train and uses
  the held-out split as validation/test. For a formal report, keep validation and test separate.
- The GTSRB benchmark has 43 classes. This implementation trains on the classes present in
  the supplied folders. To use a 15–20 class subset, include only those class folders.
- `train.py` trains three classical models and one CNN. The robustness plot currently covers
  the classical models; the CNN robustness comparison can be added as a further experiment.
- Detection boxes are candidate regions from colour segmentation and contour shape checks.
  They are not guaranteed to be true traffic signs.
