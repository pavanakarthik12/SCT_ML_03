# Skillcraft Technology – Machine Learning Internship | Task 3

Project: Dogs vs Cats image classifier (SVM + optional transfer-learning) with a small web frontend.

Summary
-------
This repository implements Task 3 for the Skillcraft Technology internship: a complete image classification project that can distinguish dogs from cats. The project includes data preparation helpers, multiple training pipelines (classical HOG+SVM and a transfer-learning CNN), a Flask front-end to upload images and get predictions, and utilities to save/load models.

What's included / implemented
-----------------------------
- A classical SVM pipeline based on HOG features:
  - `build_and_save_svm.py`: extracts HOG features from images in class folders, builds a Pipeline(StandardScaler, PCA, SVC(probability=True)), trains and saves the model as `model_improved_svm.pkl`.
  - Quick trainer for smoke testing and larger runs.
- An improved trainer with augmentation and PCA (earlier `train_improved_svm.py` and `train_improved_svm` variants were used during development).
- A transfer-learning trainer using MobileNetV2 (Keras/TensorFlow): `train_cnn.py` — trains and saves `model_tf.h5` and `labels.json`.
- A Flask frontend for user uploads and predictions: `app.py` plus templates in `templates/`:
  - Upload page (`/`) with a model-selection dropdown (lists available `.h5` and `.pkl` model files).
  - Prediction route (`/predict`) that returns a clear final sentence ("Model says: It's a dog — 78.2% confidence."), shows class probabilities when available, and displays a HOG visualization as an explanation.
- Utility to create a small synthetic dataset for smoke tests: `create_smoke_dataset.py` (generates simple cat/dog images).

Technologies and libraries used
------------------------------
- Python 3.x
- OpenCV (`opencv-python`) — image I/O and resizing
- scikit-image (`skimage`) — HOG feature extraction
- scikit-learn (`sklearn`) — SVM, PCA, Pipeline, GridSearchCV
- Pillow (`PIL`) — simple image processing and synthetic dataset generation
- joblib — saving/loading sklearn models
- TensorFlow / Keras (`tensorflow`) — MobileNetV2 transfer-learning trainer (optional)
- Flask — simple frontend for uploads and result pages
- requests, tqdm — helpers and progress bars

Key files
---------
- `SCL_ML_03.py` — original main script: load images, extract HOG, train SVM, predict single images (CLI).
- `build_and_save_svm.py` — current HOG+SVM trainer that produces `model_improved_svm.pkl`.
- `train_cnn.py` — transfer-learning trainer using MobileNetV2 that produces `model_tf.h5` and `labels.json`.
- `app.py` — Flask web app that serves upload UI and prediction results; selects TF or sklearn model automatically or by user choice.
- `templates/index.html`, `templates/result.html` — frontend pages.
- `create_smoke_dataset.py` — generate a small synthetic dataset for quick testing.
- `requirements.txt` — Python dependencies list.

How it works (implementation details)
------------------------------------
1. Data loading
   - The training scripts expect a folder layout with two class subfolders (e.g., `cats_set/` and `dogs_set/` or `dataset/cat/` and `dataset/dog/`). The loaders also try to detect folders that contain the words "cat" and "dog".

2. HOG + SVM pipeline (classical approach)
   - Convert images to grayscale and resize to 128×128.
   - Extract HOG features with `skimage.feature.hog` (orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2)).
   - Use a scikit-learn `Pipeline` with `StandardScaler`, `PCA(n_components=0.95)`, and `SVC(probability=True)`.
   - Save the trained pipeline with `joblib.dump` as a `.pkl` file (e.g., `model_improved_svm.pkl`).

3. Transfer-learning (recommended for best accuracy)
   - Use `MobileNetV2` (pretrained on ImageNet) as a feature extractor, add a pooling + dense softmax head.
   - Use `ImageDataGenerator` for augmentation (rotation, shifts, zoom, horizontal flip) and `preprocess_input` from MobileNetV2.
   - Train the top layers first, then unfreeze and fine-tune the top of the base model for a few epochs.
   - Save Keras model as `model_tf.h5` and write `labels.json` for class index mapping.

4. Frontend
   - `app.py` looks for `model_tf.h5` first (if TensorFlow is available), then falls back to `model_improved_svm.pkl` or `model_svm.pkl`.
   - When a model is selected/uploaded or present in the project root, the frontend will use it to predict the uploaded image and display:
     - A clear sentence (e.g. "Model says: It's a dog — 78.2% confidence.")
     - Class probabilities (if model exposes `predict_proba` or TF softmax output)
     - A HOG visualization as an explanation for the prediction
   - The upload page includes a dropdown of available models so the user can select which model to use for a prediction.

Quick start (development / demo)
--------------------------------
1. Install dependencies (PowerShell):
```powershell
pip install -r requirements.txt
# For CPU-only TensorFlow (smaller): pip install tensorflow-cpu
```

2. Create or confirm dataset folders. Examples supported in project root:
- `cats_set/` and `dogs_set/` (already present in this repo), or
- `dataset/cat/` and `dataset/dog/`.

3. Train a classical SVM model (quick demo):
```powershell
python build_and_save_svm.py --root . --max-per-class 100 --save model_improved_svm.pkl
```
This creates `model_improved_svm.pkl` using up to 100 images per class.

4. (Optional) Train a transfer-learning model (recommended for accuracy):
```powershell
python train_cnn.py --data-path . --save-model model_tf.h5 --epochs 5 --batch-size 16
```
This will create `model_tf.h5` and `labels.json` (requires TensorFlow).

5. Run the frontend and upload an image:
```powershell
python app.py
# Open http://127.0.0.1:5000 in your browser
```
Choose a model from the dropdown or leave blank to use the preferred model, upload an image, and view the prediction + explanation.

Notes and recommendations
-------------------------
- The HOG+SVM pipeline is fast and small but less accurate than transfer-learning for realistic datasets. Use `train_cnn.py` for better performance on varied images.
- If you need consistent probability outputs from SVM, retrain with `SVC(probability=True)` (already enabled in the scripts), but note it increases training time.
- For production, serve the model with a WSGI server (Gunicorn/Waitress) and run TensorFlow in a proper environment.

Where to go from here
---------------------
- Train the `train_cnn.py` transfer-learning model on the full dataset (500+ images per class) for best results.
- Add more augmentation (color jitter, random crop) and class balancing if your dataset is imbalanced.
- Optionally replace HOG+SVM with a small custom CNN trained from scratch or fine-tune MobileNetV2 deeper layers for higher accuracy.

If you want, I can:
- Run a GridSearch for SVM hyperparameters and produce `best_params.json`.
- Help train the TF model on your machine (guidance and tuned commands), or
- Improve the frontend visualizations and UX (confidence warnings, upload preview, example images).

---
Project root: `c:\Users\pavan\OneDrive\Desktop\SCT_ML-03`
