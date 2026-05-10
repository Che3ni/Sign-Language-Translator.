import cv2
import mediapipe as mp
import pickle
import pyttsx3
import numpy as np
import os
import threading

def init_tts():
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    return engine

def speak_text(engine, text):

    def _speak():
        engine.say(text)
        engine.runAndWait()
    
    threading.Thread(target=_speak).start()

def draw_landmarks_manual(image, landmarks):
    h, w, c = image.shape
    for lm in landmarks:
        x_px = int(lm.x * w)
        y_px = int(lm.y * h)
        cv2.circle(image, (x_px, y_px), 4, (0, 255, 0), -1)

def main():
    model_file = 'model.pkl'

    if not os.path.exists(model_file):
        print(f"Error: {model_file} not found. Please run train_model.py first.")
        return

    # Load the trained model
    print(f"Loading trained model from {model_file}...")
    with open(model_file, 'rb') as f:
        model = pickle.load(f)

    # Initialize Text-to-Speech
    engine = init_tts()

    # Initialize MediaPipe Tasks HandLandmarker
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options, 
        num_hands=1,
        running_mode=vision.RunningMode.VIDEO
    )
    detector = vision.HandLandmarker.create_from_options(options)
    smoothing_threshold = 15
    consecutive_frames = 0
    last_predicted = None
    last_spoken = None

    cap = cv2.VideoCapture(0)

    print("Starting Live Translation... Press 'q' to quit.")
    
    frame_timestamp_ms = 0
    
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

 
        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        # Process the image with MediaPipe in VIDEO mode
        frame_timestamp_ms += int(1000 / 30)
        results = detector.detect_for_video(mp_image, frame_timestamp_ms)
        
        prediction_text = "No detection"
        confidence_prob = 0.0

        if results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]
            draw_landmarks_manual(image, hand_landmarks)
            
            # Extract coordinates
            landmarks_flattened = []
            for lm in hand_landmarks:
                landmarks_flattened.extend([lm.x, lm.y, lm.z])
                
                if len(landmarks_flattened) == 63:
                    # Model prediction
                    prediction = model.predict([landmarks_flattened])[0]
                    probabilities = model.predict_proba([landmarks_flattened])[0]
                    confidence_prob = np.max(probabilities)
                    
                    # We only consider prediction valid if confidence is above some threshold
                    if confidence_prob > 0.6:
                        prediction_text = prediction
                        
                        # Check for consecutive frames
                        if prediction == last_predicted:
                            consecutive_frames += 1
                        else:
                            consecutive_frames = 1
                            last_predicted = prediction

                        if consecutive_frames >= smoothing_threshold and last_spoken != prediction:
                            print(f"\nSpoke: {prediction}")
                            speak_text(engine, prediction)
                            last_spoken = prediction
                            consecutive_frames = 0  
                    else:
                        prediction_text = "Low Confidence"
                        consecutive_frames = 0
            else:
                consecutive_frames = 0
                last_spoken = None 
                
            # Display Prediction on screen
            cv2.rectangle(image, (0, 0), (350, 60), (245, 117, 16), -1)
            cv2.putText(image, 'PREDICTED LETTER', (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(image, f'{prediction_text} ({confidence_prob:.2f})', (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, f'Frames: {consecutive_frames}/{smoothing_threshold}', (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            

            cv2.imshow('Real-Time Sign Language Translator', image)
            
            # Break loop on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
