# Skillcraft Technology – Machine Learning Internship | Task 3

## Problem Statement
Build an image classification system using SVM to classify images of **dogs (1)** and **cats (0)**.  
Use the Kaggle Dogs vs Cats Dataset:  
https://www.kaggle.com/c/dogs-vs-cats/data

## Steps Performed
1. Loaded cat/dog images and resized to 128x128.
2. Converted images to grayscale.
3. Extracted HOG features.
4. Trained SVM classifier.
5. Evaluated accuracy, classification report, and confusion matrix.
6. Optional: Saved model as `model_svm.pkl`.

## How to Run
```
pip install opencv-python scikit-image scikit-learn joblib
python SCL_ML_03.py --data-path path/to/dataset --save-model
```

## Folder Structure
dataset/
 ├── cat/
 ├── dog/

## Libraries Used
- OpenCV  
- Scikit-image  
- Scikit-learn  
- Joblib  
