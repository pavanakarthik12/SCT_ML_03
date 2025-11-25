import os
import shutil
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, 'dataset')
CAT_DIR = os.path.join(DATA_DIR, 'cat')
DOG_DIR = os.path.join(DATA_DIR, 'dog')
IMG_SIZE = (128, 128)


def ensure_dirs():
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    os.makedirs(CAT_DIR, exist_ok=True)
    os.makedirs(DOG_DIR, exist_ok=True)


def make_cat(idx):
    img = Image.new('RGB', IMG_SIZE, (40, 40, 70))
    draw = ImageDraw.Draw(img)
    # draw a face-like circle
    draw.ellipse((34, 18, 94, 78), fill=(200, 180, 170))
    # eyes
    draw.ellipse((50, 36, 58, 44), fill=(0, 0, 0))
    draw.ellipse((74, 36, 82, 44), fill=(0, 0, 0))
    # nose
    draw.polygon([(64,50),(58,60),(70,60)], fill=(120,40,40))
    # add some random speckle noise
    arr = np.array(img).astype(np.int16)
    noise = np.random.randint(-20, 20, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(os.path.join(CAT_DIR, f'cat_{idx}.jpg'))


def make_dog(idx):
    img = Image.new('RGB', IMG_SIZE, (70, 40, 40))
    draw = ImageDraw.Draw(img)
    # draw snout rectangle
    draw.rectangle((28, 30, 100, 86), fill=(200, 200, 160))
    # eyes
    draw.ellipse((46, 42, 54, 50), fill=(0, 0, 0))
    draw.ellipse((78, 42, 86, 50), fill=(0, 0, 0))
    # nose
    draw.ellipse((62,60,70,68), fill=(0,0,0))
    # ear-like triangles
    draw.polygon([(28,30),(20,10),(40,30)], fill=(90,40,40))
    draw.polygon([(100,30),(108,10),(88,30)], fill=(90,40,40))
    arr = np.array(img).astype(np.int16)
    noise = np.random.randint(-20, 20, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(os.path.join(DOG_DIR, f'dog_{idx}.jpg'))


def main():
    ensure_dirs()
    for i in range(10):
        make_cat(i)
    for i in range(10):
        make_dog(i)
    print('Created synthetic dataset:')
    print(' -', len(os.listdir(CAT_DIR)), 'cat images in', CAT_DIR)
    print(' -', len(os.listdir(DOG_DIR)), 'dog images in', DOG_DIR)


if __name__ == '__main__':
    main()
