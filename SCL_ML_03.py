import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import argparse
import joblib
from tqdm import tqdm
import zipfile

def load_images(data_path):
    images = []
    labels = []
    # Check for subfolders
    cat_dir = os.path.join(data_path, 'cats')
    dog_dir = os.path.join(data_path, 'dogs')
    if os.path.isdir(cat_dir) and os.path.isdir(dog_dir):
        for label_name, label_val in [('cats', 0), ('dogs', 1)]:
            folder = os.path.join(data_path, label_name)
            for img_name in os.listdir(folder):
                img_path = os.path.join(folder, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.resize(img, (128, 128))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                images.append(img)
                labels.append(label_val)
    else:
        # Assume flat Kaggle format
        for img_name in os.listdir(data_path):
            if img_name.lower().startswith('cat'):
                label = 0
            elif img_name.lower().startswith('dog'):
                label = 1
            else:
                continue
            img_path = os.path.join(data_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (128, 128))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            images.append(img)
            labels.append(label)
    return np.array(images), np.array(labels)

def extract_features(images):
    features = []
    for img in tqdm(images, desc='Extracting HOG features'):
        hog_feat = hog(img, pixels_per_cell=(8, 8), cells_per_block=(2, 2), orientations=9)
        features.append(hog_feat)
    return np.array(features)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=False)
    parser.add_argument('--save-model', help='Path to save trained model (e.g. model_svm.pkl)')
    parser.add_argument('--download', action='store_true', help='Download dataset from Kaggle')
    args = parser.parse_args()

    if not args.data_path and not args.download:
        parser.error("--data-path is required unless --download is used")

    if args.download:
        try:
            import kaggle
            print('Downloading dataset...')
            kaggle.api.competition_download_file('dogs-vs-cats', 'train.zip', path='.')
            print('Extracting...')
            with zipfile.ZipFile('train.zip', 'r') as zip_ref:
                zip_ref.extractall('.')
            args.data_path = 'train'
        except Exception as e:
            print(f'Error downloading dataset: {e}')
            print('Please download manually from https://www.kaggle.com/c/dogs-vs-cats/data')
            return

    print('Loading images...')
    images, labels = load_images(args.data_path)

    print('Extracting HOG features...')
    X = extract_features(images)

    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

    print('Training SVM...')
    svm = SVC(kernel='linear')
    svm.fit(X_train, y_train)

    preds = svm.predict(X_test)

    print('Accuracy:', accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
    print(confusion_matrix(y_test, preds))

    if args.save_model:
        joblib.dump(svm, args.save_model)
        print(f"Model saved as {args.save_model}")

if __name__ == "__main__":
    main()
