import cv2
import numpy as np
import tensorflow as tf
import pickle
import mediapipe as mp
from hairstyle_rules import recommend_hairstyle

# Load model and label encoder
model = tf.keras.models.load_model('backend/face_shape_model.h5')
with open('backend/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# Initialize MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)

def predict_face_shape(image_path, gender="female"):
    # Read and preprocess the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image at {image_path}")
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    
    # Preprocess with MediaPipe
    results = face_mesh.process(img)
    if results.multi_face_landmarks:
        img = img / 255.0
    else:
        print(f"Error: No face detected in {image_path}")
        return None
    
    # Predict face shape
    img = np.expand_dims(img, axis=0)
    pred = model.predict(img)
    face_shape = label_encoder.inverse_transform([np.argmax(pred)])[0]
    
    # Get hairstyle recommendations
    hairstyles = recommend_hairstyle(face_shape, gender)
    
    return {
        'face_shape': face_shape,
        'hairstyles': hairstyles,
        'gender': gender
    }

# Example usage
if _name_ == "_main_":
    # Specify the image path and gender
    image_path = "backend/dataset/images/oval/face2.jpg"  # Update this path to your image
    gender = "female"  # Change to "male" if needed
    
    # Run prediction
    result = predict_face_shape(image_path, gender)
    if result:
        print(f"Face Shape: {result['face_shape']}")
        print(f"Gender: {result['gender']}")
        print("Recommended Hairstyles:")
        for style in result['hairstyles']:
            print(f"- {style}")