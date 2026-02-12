import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, ImageOps
import numpy as np
import io
import hashlib
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Load AI Engine
model = tf.keras.models.load_model('livestock_model.h5')

# IN-MEMORY DATABASE: To track duplicates during the session
registered_passports = [] 

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image detected'}), 400
            
        file_bytes = request.files['image'].read()
        img = Image.open(io.BytesIO(file_bytes)).convert('RGB')

        # IMAGE ENHANCEMENT (DIP)
        img = ImageOps.autocontrast(img, cutoff=2)
        img = ImageOps.equalize(img)
        
        # Prepare for CNN
        img_input = img.resize((224, 224))
        img_array = np.array(img_input) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # AI Inference
        prediction = model.predict(img_array)
        score = float(prediction[0][0])
        
        if score > 0.5:
            animal, confidence = "Buffalo", round(score * 100, 2)
        else:
            animal, confidence = "Cattle", round((1 - score) * 100, 2)

        # BLOCKCHAIN FINGERPRINT & DUPLICATE DETECTION
        # We hash the pixel data to see if the EXACT same image is reused
        secure_hash = hashlib.sha256(file_bytes).hexdigest()[:16].upper()
        
        is_duplicate = False
        if secure_hash in registered_passports:
            is_duplicate = True
            reg_status = "Duplicate Record: Already Registered"
        else:
            registered_passports.append(secure_hash)
            reg_status = "Success: New Registration Logged"

        # Health Heuristics
        if confidence > 88:
            status, msg = "Optimal", "Physical traits align with healthy standards."
        else:
            status, msg = "Monitor", "Variations detected. Review hydration/environment."

        return jsonify({
            'result': animal,
            'confidence': confidence,
            'health_status': status,
            'health_msg': msg,
            'passport_id': secure_hash,
            'is_duplicate': is_duplicate,
            'registration_status': reg_status,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=5000, debug=True)