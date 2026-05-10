import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

def main():
    dataset_file = 'dataset.csv'
    model_file = 'model.pkl'

    if not os.path.exists(dataset_file):
        print(f"Error: {dataset_file} not found. Please run collect_data.py first to gather data.")
        return

    print(f"Loading data from {dataset_file}...")
    # Add encoding_errors='ignore' to handle cases where non-utf8 keys were accidentally captured
    df = pd.read_csv(dataset_file, encoding='utf-8', encoding_errors='ignore')
    
    # Clean up any potential garbage labels caught by accident (must be exact length 1 and alphabetic)
    df = df[df['label'].astype(str).str.isalpha()]
    df = df[df['label'].astype(str).str.len() == 1]
    
    if df.empty:
        print("Dataset is empty. Please collect some data first.")
        return
        
    # Separate features and labels
    X = df.drop('label', axis=1).values
    y = df['label'].values

    # Check if we have at least 2 classes to train a classifier
    if len(np.unique(y)) < 2:
        print("Not enough classes found in dataset. Please collect data for at least 2 different letters.")
        return

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    # Initialize the Support Vector Machine Classifier
    # probability=True allows predict_proba to be used later for confidence scoring
    print("Training Support Vector Machine model...")
    model = SVC(kernel='linear', probability=True, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate the model
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # Export the trained model
    print(f"Saving model to {model_file}...")
    with open(model_file, 'wb') as f:
        pickle.dump(model, f)
        
    print("Done! Model is ready for use in app.py.")

if __name__ == '__main__':
    main()
