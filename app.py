from flask import Flask, request, render_template
import os
import io
import base64
import json
from PIL import Image
import numpy as np
import joblib

# Try to import TensorFlow (optional)
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model as tf_load_model
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as tf_preprocess_input
except Exception:
    tf = None
    tf_load_model = None
    tf_preprocess_input = None

from skimage.feature import hog

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)


def image_to_base64(pil_img, fmt='PNG'):
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    data = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f'data:image/{fmt.lower()};base64,' + data


def load_preferred_model():
    # priority: model_tf.h5, model_improved_svm.pkl, model_svm.pkl
    tf_path = os.path.join(APP_ROOT, 'model_tf.h5')
    sk_path = os.path.join(APP_ROOT, 'model_improved_svm.pkl')
    sk_path2 = os.path.join(APP_ROOT, 'model_svm.pkl')

    if os.path.exists(tf_path) and tf_load_model is not None:
        try:
            m = tf_load_model(tf_path)
            return ('tf', tf_path, m)
        except Exception:
            pass
    if os.path.exists(sk_path):
        try:
            m = joblib.load(sk_path)
            return ('sk', sk_path, m)
        except Exception:
            pass
    if os.path.exists(sk_path2):
        try:
            m = joblib.load(sk_path2)
            return ('sk', sk_path2, m)
        except Exception:
            pass
    return (None, None, None)


def list_models():
    # list model files in project root for selection
    files = []
    for name in os.listdir(APP_ROOT):
        if name.endswith('.h5') or name.endswith('.pkl'):
            files.append(name)
    # sort with tf models first
    files.sort()
    return files


def load_model_from_path(model_path):
    # returns tuple (type, path, model)
    if not os.path.isabs(model_path):
        model_path = os.path.join(APP_ROOT, model_path)
    if not os.path.exists(model_path):
        return (None, None, None)
    is_tf = False
    model = None
    if (model_path.endswith('.h5') or os.path.isdir(model_path)) and tf_load_model is not None:
        try:
            model = tf_load_model(model_path)
            is_tf = True
            return ('tf', model_path, model)
        except Exception:
            model = None
    # fallback to sklearn joblib
    try:
        model = joblib.load(model_path)
        return ('sk', model_path, model)
    except Exception:
        return (None, None, None)


def predict_from_pil_image(pil_img, model_tuple):
    model_type, model_path, model = model_tuple
    # compute HOG for explanation
    img_gray = pil_img.convert('L').resize((128, 128))
    img_arr = np.array(img_gray).astype('float32') / 255.0
    features, hog_image = hog(img_arr, orientations=9, pixels_per_cell=(8, 8),
                              cells_per_block=(2, 2), block_norm='L2-Hys', visualize=True, feature_vector=True)

    probabilities = None
    pred = None
    score = None

    if model_type == 'tf' and tf is not None:
        # preprocess for MobileNetV2-like models
        target_size = (model.input.shape[1], model.input.shape[2])
        img_rgb = pil_img.convert('RGB').resize(target_size)
        arr = np.array(img_rgb).astype('float32')
        arr = tf_preprocess_input(arr)
        arr = np.expand_dims(arr, axis=0)
        proba = model.predict(arr).ravel()
        probabilities = {str(i): float(proba[i]) for i in range(len(proba))}
        pred = int(np.argmax(proba))
    elif model_type == 'sk':
        X = features.reshape(1, -1)
        # sklearn pipeline
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X).ravel()
            classes = list(model.classes_)
            probabilities = {str(classes[i]): float(proba[i]) for i in range(len(proba))}
            pred = int(classes[int(np.argmax(proba))])
        else:
            pred = int(model.predict(X)[0])
            if hasattr(model, 'decision_function'):
                try:
                    score = float(model.decision_function(X).ravel()[0])
                except Exception:
                    score = None
    else:
        raise RuntimeError('No model loaded')

    # final sentence and confidence
    confidence = None
    if probabilities is not None:
        confidence = probabilities.get(str(pred), None)

    if confidence is not None:
        final_text = f"Model says: It's a {'dog' if pred==1 else 'cat'} — {confidence*100:.1f}% confidence."
    else:
        if score is not None:
            final_text = f"Model says: It's a {'dog' if pred==1 else 'cat'} (decision score {score:.3f})."
        else:
            final_text = f"Model says: It's a {'dog' if pred==1 else 'cat'} (confidence unavailable)."

    # prepare images for display
    orig_b64 = image_to_base64(pil_img.convert('RGB'))
    # normalize hog_image
    hog_vis = (hog_image - hog_image.min())
    if hog_vis.max() != 0:
        hog_vis = (hog_vis / hog_vis.max() * 255).astype('uint8')
    else:
        hog_vis = hog_vis.astype('uint8')
    hog_pil = Image.fromarray(hog_vis).convert('RGB')
    hog_b64 = image_to_base64(hog_pil)

    return {
        'label': pred,
        'label_name': 'dog (1)' if pred == 1 else 'cat (0)',
        'score': score,
        'probabilities': probabilities,
        'confidence': confidence,
        'final_text': final_text,
        'original_image': orig_b64,
        'hog_image': hog_b64
    }


@app.route('/', methods=['GET'])
def index():
    models = list_models()
    return render_template('index.html', models=models)


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return 'No image uploaded', 400
    f = request.files['image']
    try:
        pil_img = Image.open(f.stream)
    except Exception as e:
        return f'Could not read uploaded image: {e}', 400

    # check if user selected a model
    selected = request.form.get('model_choice')
    if selected:
        model_tuple = load_model_from_path(selected)
    else:
        model_tuple = load_preferred_model()

    if model_tuple[0] is None:
        return 'No model found. Train a model first and place model_tf.h5 or model_improved_svm.pkl in the project folder.', 500

    try:
        result = predict_from_pil_image(pil_img, model_tuple)
    except Exception as e:
        return f'Prediction error: {e}', 500

    # render result
    return render_template('result.html', final_text=result['final_text'], label_name=result['label_name'],
                           reason=(result['probabilities'] or result['score']), probabilities=result['probabilities'],
                           original_image=result['original_image'], hog_image=result['hog_image'])


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
