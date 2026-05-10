# Sign Language Translator

A real-time, local, desktop-based Sign Language Alphabet Translator built with Python. 

This project uses your computer's webcam to capture hand gestures, detects hand landmarks using **Google MediaPipe**, classifies the gesture using a custom-trained **Scikit-Learn Machine Learning model**, and speaks the translated letter out loud using **Text-to-Speech (TTS)**.

## Features

- **Real-Time Detection:** Tracks hand landmarks at 30+ FPS using OpenCV and MediaPipe.
- **Custom ML Model:** A custom-trained Random Forest or SVM (via scikit-learn) trained on your specific hand gestures.
- **Text-to-Speech (TTS):** Automatically speaks the translated letter out loud once the gesture is held for a set number of frames (confidence threshold).
- **Three-Step Pipeline:** Includes scripts for collecting your own data, training the model, and running the live application.

## Prerequisites

Make sure you have Python installed, and then install the required dependencies:

```bash
pip install -r requirements.txt
```

*Note: You may also need to download the `hand_landmarker.task` file from MediaPipe if it's not already in your repository.*

## How the Project Works

The project is split into three main scripts to give you full control over the AI pipeline:

### 1. Data Collection (`collect_data.py`)
This script activates your webcam and prompts you to perform specific sign language gestures. It uses MediaPipe to detect the 21 3D landmarks of your hand and saves those exact coordinates (X, Y, Z) into a `dataset.csv` file, labeled with the correct letter.

### 2. Model Training (`train_model.py`)
This script takes the `dataset.csv` file and trains a Scikit-Learn Machine Learning classifier. It learns the mathematical relationship between the 63 coordinates (21 landmarks × 3 axes) and the specific sign language letter. Once trained, the model is exported as `model.pkl`.

### 3. Live Translation (`app.py`)
This is the main application. When you run it:
1. It loads `model.pkl` and initializes the webcam and Text-to-Speech engine.
2. It captures each frame, extracts your hand's coordinates using MediaPipe, and feeds them into the model.
3. The model predicts the letter with a certain confidence percentage.
4. If the confidence is high enough and the gesture is held steady for a few consecutive frames (to prevent accidental misreads), it prints the letter on screen and uses `pyttsx3` to speak the letter out loud.

## Usage

To run the live translator (assuming you have already generated `model.pkl`):

```bash
python app.py
```

Press `q` to quit the application.
