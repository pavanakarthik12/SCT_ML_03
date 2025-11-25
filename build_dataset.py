#!/usr/bin/env python3
"""
build_dataset.py

Download cat and dog image URLs and create a cleaned dataset with 500 cats and 500 dogs.
Saves images into dataset/cat and dataset/dog as 128x128 JPG files.

Usage:
    python build_dataset.py

This script uses the two URL lists provided in the task:
- CAT: https://raw.githubusercontent.com/duangenquan/CatDogDataset/master/cat_urls.txt
- DOG: https://raw.githubusercontent.com/duangenquan/CatDogDataset/master/dog_urls.txt

The script will download, resize, and save images. Corrupted or unreadable images are removed.
"""
import os
import requests
from PIL import Image
from io import BytesIO
from tqdm import tqdm
import concurrent.futures

CAT_URLS = 'https://raw.githubusercontent.com/duangenquan/CatDogDataset/master/cat_urls.txt'
DOG_URLS = 'https://raw.githubusercontent.com/duangenquan/CatDogDataset/master/dog_urls.txt'

OUT_DIR = 'dataset'
CAT_DIR = os.path.join(OUT_DIR, 'cat')
DOG_DIR = os.path.join(OUT_DIR, 'dog')

TARGET_SIZE = (128, 128)
NUM_PER_CLASS = 500
TIMEOUT = 10


def _read_url_list(url):
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        lines = [ln.strip() for ln in r.text.splitlines() if ln.strip()]
        return lines
    except Exception as e:
        # Try to fallback to local file with same name if present
        local_name = os.path.basename(url)
        if os.path.exists(local_name):
            print(f"Warning: remote URL failed ({e}). Falling back to local '{local_name}'.")
            with open(local_name, 'r', encoding='utf8') as f:
                return [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        # otherwise re-raise to let caller handle and show a friendly message
        raise


def _download_and_save(url, out_path):
    try:
        r = requests.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        img = Image.open(BytesIO(r.content)).convert('RGB')
        img = img.resize(TARGET_SIZE, Image.ANTIALIAS)
        img.save(out_path, format='JPEG', quality=85)
        return True
    except Exception:
        # skip corrupted or failed
        try:
            if os.path.exists(out_path):
                os.remove(out_path)
        except Exception:
            pass
        return False


def prepare_folder(path):
    os.makedirs(path, exist_ok=True)


def build_class(url_list, out_folder, num_images):
    prepare_folder(out_folder)
    success = 0
    idx = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as exe:
        futures = []
        for url in url_list:
            if success >= num_images:
                break
            idx += 1
            fname = f'{idx:04d}.jpg'
            out_path = os.path.join(out_folder, fname)
            futures.append((exe.submit(_download_and_save, url, out_path), out_path))

        for fut, out_path in tqdm(futures, desc=f'Downloading to {out_folder}'):
            ok = fut.result()
            if ok:
                success += 1
            else:
                # remove partial file if exists
                try:
                    if os.path.exists(out_path):
                        os.remove(out_path)
                except Exception:
                    pass
            if success >= num_images:
                break

    return success


def main():
    print('Reading URL lists...')
    try:
        cat_urls = _read_url_list(CAT_URLS)
    except Exception as e:
        print(f"Error fetching cat URL list: {e}")
        print("Please download the cat URL list manually and save it as 'cat_urls.txt' in this folder, or check your internet connection.")
        return
    try:
        dog_urls = _read_url_list(DOG_URLS)
    except Exception as e:
        print(f"Error fetching dog URL list: {e}")
        print("Please download the dog URL list manually and save it as 'dog_urls.txt' in this folder, or check your internet connection.")
        return

    print(f'Found {len(cat_urls)} cat URLs and {len(dog_urls)} dog URLs')

    prepare_folder(OUT_DIR)
    prepare_folder(CAT_DIR)
    prepare_folder(DOG_DIR)

    print('Downloading cats...')
    cat_success = build_class(cat_urls, CAT_DIR, NUM_PER_CLASS)
    print(f'Cats downloaded: {cat_success}/{NUM_PER_CLASS}')

    print('Downloading dogs...')
    dog_success = build_class(dog_urls, DOG_DIR, NUM_PER_CLASS)
    print(f'Dogs downloaded: {dog_success}/{NUM_PER_CLASS}')

    total = 0
    for root, dirs, files in os.walk(OUT_DIR):
        for f in files:
            if f.lower().endswith('.jpg'):
                total += 1

    print(f'Total images in dataset: {total}')


if __name__ == '__main__':
    main()
