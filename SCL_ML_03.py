"""SCL_ML_03.py

Dogs vs Cats classification using HOG features and an SVM classifier.

Functions:
- load_images(data_path, img_size=(128,128), max_per_class=None)
- extract_features(images)
- train_svm(X_train, y_train)
- main() -- CLI with --data-path and --save-model
"""

import os
import argparse
import joblib
from glob import glob

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm


def load_images(data_path, img_size=(128, 128), max_per_class=None):
    """Load images and labels from `data_path`.

    Accepts either:
      - `data_path/cat/` and `data_path/dog/` subfolders, or
      - a flat folder with filenames starting `cat` or `dog` (Kaggle style).

    Returns:
      images: numpy array (N, H, W) grayscale
      labels: numpy array (N,) with cat=0, dog=1
    """
    images = []
    labels = []

    cat_dir = os.path.join(data_path, 'cat')
    dog_dir = os.path.join(data_path, 'dog')

    def _safe_load(path, label):
        try:
            img = cv2.imread(path)
            if img is None:
                return False
            img = cv2.resize(img, img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            images.append(img)
            labels.append(label)
            return True
        except Exception:
            try:
                os.remove(path)
            except Exception:
                pass
            return False

    if os.path.isdir(cat_dir) and os.path.isdir(dog_dir):
        # load from subfolders
        for folder, label in [(cat_dir, 0), (dog_dir, 1)]:
            files = sorted(glob(os.path.join(folder, '*')))
            cnt = 0
            for f in files:
                if max_per_class and cnt >= max_per_class:
                    break
                if _safe_load(f, label):
                    cnt += 1
    else:
        # flat folder with filenames like cat.0.jpg / dog.0.jpg
        files = sorted(glob(os.path.join(data_path, '*')))
        for f in files:
            name = os.path.basename(f).lower()
            if name.startswith('cat'):
                _safe_load(f, 0)
            elif name.startswith('dog'):
                _safe_load(f, 1)

    images = np.array(images)
    labels = np.array(labels)
    return images, labels


def extract_features(images, pixels_per_cell=(8, 8), cells_per_block=(2, 2), orientations=9):
    """Extract HOG features for a list/array of grayscale images."""
    feats = []
    for img in tqdm(images, desc='Extracting HOG'):
        imgf = img.astype('float32') / 255.0
        h = hog(imgf, orientations=orientations,
                pixels_per_cell=pixels_per_cell,
                cells_per_block=cells_per_block,
                block_norm='L2-Hys', feature_vector=True)
        feats.append(h)
    return np.array(feats)


def train_svm(X_train, y_train, kernel='linear', C=1.0):
    clf = SVC(kernel=kernel, C=C, random_state=42)
    clf.fit(X_train, y_train)
    return clf


def main():
    parser = argparse.ArgumentParser(description='Dogs vs Cats classification using HOG + SVM')
    parser.add_argument('--data-path', required=False, help='Path to dataset (dataset/ with cat/ and dog/ subfolders)')
    parser.add_argument('--save-model', default=None, help='Path to save trained model (model_svm.pkl)')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test split fraction')
    parser.add_argument('--max-per-class', type=int, default=None, help='Limit images per class for quick runs')
    parser.add_argument('--predict-image', default=None, help='Path to single image to predict (jpg/png)')
    parser.add_argument('--model', default=None, help='Path to saved model (required with --predict-image)')
    args = parser.parse_args()

    # Single-image prediction mode
    if args.predict_image:
        if not args.model:
            parser.error('--model is required when using --predict-image')
        if not os.path.exists(args.predict_image):
            print('Predict image not found:', args.predict_image)
            return
        if not os.path.exists(args.model):
            print('Model file not found:', args.model)
            return

        # load and preprocess image
        img = cv2.imread(args.predict_image)
        if img is None:
            print('Could not read image:', args.predict_image)
            return
        img = cv2.resize(img, (128, 128))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        feat = extract_features([img])
        model = joblib.load(args.model)
        pred = model.predict(feat)[0]
        label_name = 'dog (1)' if int(pred) == 1 else 'cat (0)'
        print(f'Prediction for {args.predict_image}: {label_name} (label={pred})')
        return

    # Training mode (default)
    if not args.data_path:
        parser.error('--data-path is required for training mode')

    print('Loading images from', args.data_path)
    images, labels = load_images(args.data_path, img_size=(128, 128), max_per_class=args.max_per_class)
    if len(images) == 0:
        print('No images found. Exiting.')
        return

    print(f'Total images: {len(images)}  (cats={(labels==0).sum()}, dogs={(labels==1).sum()})')

    print('Extracting features...')
    X = extract_features(images)

    print('Creating train/test split...')
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=args.test_size, random_state=42, stratify=labels)

    print('Training SVM...')
    model = train_svm(X_train, y_train, kernel='linear')

    print('Predicting on test set...')
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {acc:.4f}')

    print('\nClassification Report:')
    print(classification_report(y_test, y_pred, target_names=['cat (0)', 'dog (1)']))

    print('Confusion Matrix:')
    print(confusion_matrix(y_test, y_pred))

    if args.save_model:
        print('Saving model to', args.save_model)
        joblib.dump(model, args.save_model)
        print('Model saved.')


if __name__ == '__main__':
    main()
