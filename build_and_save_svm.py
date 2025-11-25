import os
import argparse
import joblib
from glob import glob
from tqdm import tqdm
import numpy as np
import cv2
from skimage.feature import hog
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC


def load_images_from_folders(root, max_per_class=None, img_size=(128,128)):
    cats = []
    dogs = []
    # support cats_set / dogs_set or dataset/cat dataset/dog
    cat_dir = os.path.join(root, 'cat')
    dog_dir = os.path.join(root, 'dog')
    if not os.path.isdir(cat_dir) or not os.path.isdir(dog_dir):
        cat_dir = os.path.join(root, 'cats_set')
        dog_dir = os.path.join(root, 'dogs_set')

    if not os.path.isdir(cat_dir) or not os.path.isdir(dog_dir):
        # try to find any folders with 'cat' and 'dog' in name
        for entry in os.listdir(root):
            p = os.path.join(root, entry)
            if not os.path.isdir(p):
                continue
            name = entry.lower()
            if 'cat' in name and not cats:
                cat_dir = p
            if 'dog' in name and not dogs:
                dog_dir = p

    if not os.path.isdir(cat_dir) or not os.path.isdir(dog_dir):
        raise ValueError('Could not find class folders under: ' + root)

    def _load_from(d, label, target_list):
        files = sorted(glob(os.path.join(d, '*')))
        cnt = 0
        for f in files:
            if max_per_class and cnt >= max_per_class:
                break
            img = cv2.imread(f)
            if img is None:
                continue
            img = cv2.resize(img, img_size)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            target_list.append(gray)
            cnt += 1

    _load_from(cat_dir, 0, cats)
    _load_from(dog_dir, 1, dogs)

    X = np.array(cats + dogs)
    y = np.array([0]*len(cats) + [1]*len(dogs))
    return X, y


def extract_hog(images):
    feats = []
    for img in tqdm(images, desc='Extracting HOG'):
        imgf = img.astype('float32') / 255.0
        h = hog(imgf, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), block_norm='L2-Hys', feature_vector=True)
        feats.append(h)
    return np.array(feats)


def build_pipeline(pca_var=0.95):
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=pca_var, svd_solver='full')),
        ('svc', SVC(kernel='rbf', probability=True, random_state=42))
    ])
    return pipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='.', help='Project root containing class folders')
    parser.add_argument('--max-per-class', type=int, default=100, help='Limit images per class (for quick runs)')
    parser.add_argument('--save', default='model_improved_svm.pkl', help='Path to save model')
    args = parser.parse_args()

    print('Loading images...')
    X_img, y = load_images_from_folders(args.root, max_per_class=args.max_per_class)
    print('Images loaded:', X_img.shape, 'labels:', np.bincount(y))

    print('Extracting features...')
    X = extract_hog(X_img)
    print('Feature matrix shape:', X.shape)

    print('Building pipeline...')
    pipe = build_pipeline()

    print('Training...')
    pipe.fit(X, y)

    print('Saving model to', args.save)
    joblib.dump(pipe, args.save)
    print('Saved.')


if __name__ == '__main__':
    main()
