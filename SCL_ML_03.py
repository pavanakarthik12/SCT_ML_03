"""
train_cnn.py

Transfer-learning trainer using MobileNetV2 (Keras / TensorFlow).

Usage (example):
  pip install -r requirements.txt  # ensure tensorflow is installed
  python train_cnn.py --data-path . --save-model model_tf.h5 --epochs 5 --batch-size 16

Dataset layout supported:
  - `data-path/cat/` and `data-path/dog/`, OR
  - `cats_set/` and `dogs_set/` under data-path, OR
  - any subfolders containing "cat" and "dog" in their names.

The script saves a Keras `.h5` model and a `labels.json` mapping file.
"""

import os
import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


def detect_class_folders(data_path):
    # try common layouts
    candidates = []
    p = Path(data_path)
    if (p / 'cat').is_dir() and (p / 'dog').is_dir():
        return str(p / 'cat'), str(p / 'dog')
    if (p / 'cats_set').is_dir() and (p / 'dogs_set').is_dir():
        return str(p / 'cats_set'), str(p / 'dogs_set')
    # fallback: find folders with cat and dog in name
    cat_dir = None
    dog_dir = None
    for child in p.iterdir():
        if not child.is_dir():
            continue
        name = child.name.lower()
        if 'cat' in name and cat_dir is None:
            cat_dir = str(child)
        if 'dog' in name and dog_dir is None:
            dog_dir = str(child)
    return cat_dir, dog_dir


def build_model(img_size=(160, 160), dropout=0.3, lr=1e-4, num_classes=2):
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_size[0], img_size[1], 3))
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(dropout)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base.input, outputs=outputs)
    # freeze base
    for layer in base.layers:
        layer.trainable = False
    model.compile(optimizer=Adam(lr), loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True, help='Root path containing class folders')
    parser.add_argument('--save-model', default='model_tf.h5')
    parser.add_argument('--img-size', type=int, nargs=2, default=(160, 160))
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--val-split', type=float, default=0.2)
    parser.add_argument('--fine-tune-epochs', type=int, default=3)
    args = parser.parse_args()

    cat_dir, dog_dir = detect_class_folders(args.data_path)
    if not cat_dir or not dog_dir:
        print('Could not detect class folders under', args.data_path)
        return

    # build a temporary combined folder structure for flow_from_directory
    # We will create a small structure in memory by using flow_from_directory on parent
    # So create a parent containing two folders named 'cat' and 'dog' pointing to those paths

    # Use ImageDataGenerator with augmentation
    train_gen = ImageDataGenerator(preprocessing_function=preprocess_input,
                                   rotation_range=20, width_shift_range=0.1, height_shift_range=0.1,
                                   shear_range=0.1, zoom_range=0.1, horizontal_flip=True,
                                   validation_split=args.val_split)

    # We'll assume user provided a folder where cat & dog are siblings.
    # If cat_dir and dog_dir are not siblings, create a temp folder mapping (skipped here).
    # Simpler approach: require that --data-path contains two subfolders 'cat' and 'dog' or similar.

    # Use flow_from_directory expecting subfolders 'cat' and 'dog' under data-path
    train_flow = train_gen.flow_from_directory(args.data_path, target_size=tuple(args.img_size),
                                               batch_size=args.batch_size, class_mode='categorical',
                                               subset='training', shuffle=True)
    val_flow = train_gen.flow_from_directory(args.data_path, target_size=tuple(args.img_size),
                                             batch_size=args.batch_size, class_mode='categorical',
                                             subset='validation', shuffle=False)

    model = build_model(img_size=tuple(args.img_size), num_classes=len(train_flow.class_indices))
    print('Class indices:', train_flow.class_indices)

    # train base
    model.fit(train_flow, validation_data=val_flow, epochs=args.epochs)

    # fine-tune: unfreeze some layers
    base = model.layers[0]
    for layer in base.layers[-50:]:
        layer.trainable = True
    model.compile(optimizer=Adam(1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_flow, validation_data=val_flow, epochs=args.fine_tune_epochs)

    # save model and labels
    model.save(args.save_model)
    labels = {v: k for k, v in train_flow.class_indices.items()}  # index->label
    with open('labels.json', 'w') as f:
        json.dump(labels, f)
    print('Saved model to', args.save_model)
    print('Saved labels.json')


if __name__ == '__main__':
    main()
