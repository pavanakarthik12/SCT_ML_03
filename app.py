from flask import Flask, request, render_template
import os
import io
import base64
from PIL import Image
import numpy as np
import joblib
import cv2
from skimage.feature import hog

APP_ROOT = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)


def pil_to_cv2(img_pil):
    arr = np.array(img_pil.convert('RGB'))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv2_to_pil(img_cv):
    img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img)


def image_to_base64(pil_img, fmt='PNG'):
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    data = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f'data:image/{fmt.lower()};base64,' + data


def predict_from_pil_image(pil_img, model_path=None):
    # preprocess
    img = pil_img.resize((128, 128)).convert('L')
    img_arr = np.array(img)

    # HOG features + visualization
    features, hog_image = hog(img_arr, orientations=9, pixels_per_cell=(8, 8),
                              cells_per_block=(2, 2), block_norm='L2-Hys', visualize=True, feature_vector=True)

    if model_path is None:
        raise ValueError('model_path is required')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model not found: {model_path}')

    model = joblib.load(model_path)

    X = features.reshape(1, -1)
    pred = model.predict(X)[0]
    score = None
    if hasattr(model, 'decision_function'):
        try:
            score = float(model.decision_function(X).ravel()[0])
        except Exception:
            score = None

    # convert hog_image to PIL for embedding
    # normalize hog image for display
    hog_vis = (hog_image - hog_image.min())
    if hog_vis.max() != 0:
        hog_vis = (hog_vis / hog_vis.max() * 255).astype('uint8')
    else:
        hog_vis = hog_vis.astype('uint8')
    hog_pil = Image.fromarray(hog_vis).convert('RGB')

    return {
        'label': int(pred),
        'label_name': 'dog (1)' if int(pred) == 1 else 'cat (0)',
        'score': score,
        'original_pil': pil_img.copy(),
        'hog_pil': hog_pil
    }


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return 'No image uploaded', 400
    f = request.files['image']
    model_path = request.form.get('model_path') or os.path.join(APP_ROOT, 'model_svm.pkl')

    try:
        pil_img = Image.open(f.stream)
    except Exception as e:
        return f'Could not read uploaded image: {e}', 400

    try:
        result = predict_from_pil_image(pil_img, model_path=model_path)
    except Exception as e:
        return f'Prediction error: {e}', 500

    orig_b64 = image_to_base64(result['original_pil'], fmt='PNG')
    hog_b64 = image_to_base64(result['hog_pil'], fmt='PNG')

    # build a human-readable reason
    reason = ''
    if result['score'] is not None:
        reason = f"Decision score = {result['score']:.4f}. Positive score => dog, negative => cat."
    else:
        reason = 'Decision score not available; model predicted based on learned HOG features.'

    return render_template('result.html', label_name=result['label_name'], score=result['score'],
                           reason=reason, original_image=orig_b64, hog_image=hog_b64, model_path=model_path)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
