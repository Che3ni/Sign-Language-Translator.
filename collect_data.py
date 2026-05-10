import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
import os

def init_csv(filename):
    if not os.path.exists(filename):
        with open(filename, mode='w', newline='') as f:
            writer = csv.writer(f)
            # Create headers: label, x1, y1, z1, ..., x21, y21, z21
            headers = ['label']
            for i in range(21):
                headers.extend([f'x{i}', f'y{i}', f'z{i}'])
            writer.writerow(headers)

def draw_landmarks_manual(image, landmarks):
    h, w, c = image.shape
    for lm in landmarks:
        x_px = int(lm.x * w)
        y_px = int(lm.y * h)
        cv2.circle(image, (x_px, y_px), 4, (0, 255, 0), -1)

def main():
    dataset_file = 'dataset.csv'
    init_csv(dataset_file)
    
    # Initialize MediaPipe Tasks HandLandmarker
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options, 
        num_hands=1,
        running_mode=vision.RunningMode.VIDEO
    )
    detector = vision.HandLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(0)
    
    frame_timestamp_ms = 0

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue
        
        image = cv2.flip(image, 1)
        # Convert the BGR image to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        # Process the image and find hands in VIDEO mode
        frame_timestamp_ms += int(1000 / 30) 
        results = detector.detect_for_video(mp_image, frame_timestamp_ms)
        
        landmarks_flattened = []
        
        if results.hand_landmarks:
            # only process the first detected hand
            hand_landmarks = results.hand_landmarks[0]
            
            # Draw the hand annotations 
            draw_landmarks_manual(image, hand_landmarks)
            
            # Extract landmarks
            for lm in hand_landmarks:
                landmarks_flattened.extend([lm.x, lm.y, lm.z])
        
        cv2.putText(image, "Press A-Z to capture. Press 'q' to quit.", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('Sign Language Data Collection', image)
        
        key = cv2.waitKey(1) & 0xFF
        
        # Break on 'q'
        if key == ord('q'):
            break
            
        # If an alphabet key is pressed AND a hand is detected
        if getattr(str, 'isalpha', lambda x: x.isalpha())(chr(key)) and len(landmarks_flattened) == 63:
            letter = chr(key).upper()
            with open(dataset_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([letter] + landmarks_flattened)
            print(f"Captured {letter}")
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
