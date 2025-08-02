#!/usr/bin/env python3

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('rf_training.log')
    ]
)

def load_and_prepare_data():
    """
    Load and prepare the data for training.
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, feature_names)
    """
    # Load standardized features
    logging.info("Loading standardized features...")
    df = pd.read_csv('data/extracted_features/audio_features_standardized.csv')
    
    # Load feature order
    logging.info("Loading feature order...")
    with open('models/feature_order.json', 'r') as f:
        feature_order = json.load(f)
    
    # Reorder columns according to feature order
    df = df[feature_order + ['label']]
    
    # Split features and labels
    X = df.drop('label', axis=1)
    y = df['label']
    
    # Split into train and test sets
    logging.info("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, X.columns

def train_model(X_train, y_train):
    """
    Train the Random Forest model.
    
    Args:
        X_train: Training features
        y_train: Training labels
    
    Returns:
        RandomForestClassifier: Trained model
    """
    logging.info("Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model and generate performance metrics.
    
    Args:
        model: Trained Random Forest model
        X_test: Test features
        y_test: Test labels
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Log metrics
    logging.info("\nModel Performance Metrics:")
    logging.info(f"Accuracy: {accuracy:.4f}")
    logging.info(f"Precision: {precision:.4f}")
    logging.info(f"Recall: {recall:.4f}")
    logging.info(f"F1 Score: {f1:.4f}")
    
    return y_pred

def plot_confusion_matrix(y_test, y_pred):
    """
    Create and save confusion matrix plot.
    
    Args:
        y_test: True labels
        y_pred: Predicted labels
    """
    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Create plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix - Random Forest')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Ensure directory exists
    os.makedirs('models/plots', exist_ok=True)
    
    # Save plot
    plt.savefig('models/plots/confusion_matrix_rf.png')
    plt.close()
    logging.info("Confusion matrix plot saved to models/plots/confusion_matrix_rf.png")

def plot_feature_importance(model, feature_names):
    """
    Create and save feature importance plot.
    
    Args:
        model: Trained Random Forest model
        feature_names: List of feature names
    """
    # Get feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Plot top 10 features
    plt.figure(figsize=(10, 6))
    plt.title('Top 10 Feature Importances')
    plt.bar(range(10), importances[indices[:10]])
    plt.xticks(range(10), [feature_names[i] for i in indices[:10]], rotation=45, ha='right')
    plt.tight_layout()
    
    # Save plot
    plt.savefig('models/plots/feature_importance_rf.png')
    plt.close()
    
    # Log top 10 features
    logging.info("\nTop 10 Feature Importances:")
    for i in range(10):
        logging.info(f"{feature_names[indices[i]]}: {importances[indices[i]]:.4f}")

def main():
    """
    Main function to orchestrate the training and evaluation process.
    """
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('models/plots', exist_ok=True)
    
    # Load and prepare data
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare_data()
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Evaluate model
    y_pred = evaluate_model(model, X_test, y_test)
    
    # Create plots
    plot_confusion_matrix(y_test, y_pred)
    plot_feature_importance(model, feature_names)
    
    # Save model
    model_path = 'models/audio_rf_model.joblib'
    joblib.dump(model, model_path)
    logging.info(f"Model saved to {model_path}")

if __name__ == "__main__":
    main() 