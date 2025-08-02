#!/usr/bin/env python3
#This script is used to train the audio classification model with Logistic Regression algotithm
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import logging
from pathlib import Path
from typing import Tuple, List

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('model_training.log')
    ]
)
logger = logging.getLogger(__name__)

class AudioModelTrainer:
    """
    Class for training audio classification models.
    Supports both Logistic Regression and Random Forest models.
    """
    
    def __init__(self, model_type: str = 'lr'):
        """
        Initialize the trainer.
        
        Args:
            model_type (str): Type of model to train ('lr' or 'rf')
        """
        self.model_type = model_type.lower()
        if self.model_type not in ['lr', 'rf']:
            raise ValueError("model_type must be either 'lr' or 'rf'")
        
        # Create necessary directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('models/plots', exist_ok=True)
        
        # Initialize model
        self.model = self._create_model()
        
    def _create_model(self):
        """Create and return the appropriate model."""
        if self.model_type == 'lr':
            return LogisticRegression(random_state=42, max_iter=1000)
        else:  # rf
            return RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load and prepare the feature data.
        
        Returns:
            Tuple[pd.DataFrame, pd.Series]: Features (X) and labels (y)
        """
        try:
            # Load the standardized features
            data = pd.read_csv('data/extracted_features/audio_features_standardized.csv')
            logger.info(f"Loaded data with shape: {data.shape}")
            
            # Separate features and labels
            X = data.drop(['filename', 'label'], axis=1)
            y = data['label']
            
            # Store feature names
            self.feature_names = X.columns.tolist()
            
            # Save feature order
            with open("models/feature_order.json", "w") as f:
                json.dump(self.feature_names, f)
            logger.info(f"Saved feature order to models/feature_order.json")
            
            # Log class distribution
            class_counts = y.value_counts()
            logger.info("\nClass Distribution:")
            for label, count in class_counts.items():
                logger.info(f"{label}: {count} samples")
            
            return X, y
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def train_model(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the model and evaluate its performance.
        
        Args:
            X (pd.DataFrame): Feature matrix
            y (pd.Series): Target labels
        """
        try:
            # Split data with stratification
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=42
            )
            logger.info(f"Training set shape: {X_train.shape}")
            logger.info(f"Test set shape: {X_test.shape}")
            
            # Train model
            logger.info(f"Training {self.model_type.upper()} model...")
            self.model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = self.model.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            # Log metrics
            logger.info("\nModel Performance Metrics:")
            logger.info(f"Accuracy: {accuracy:.4f}")
            logger.info(f"Precision: {precision:.4f}")
            logger.info(f"Recall: {recall:.4f}")
            logger.info(f"F1 Score: {f1:.4f}")
            
            # Create confusion matrix plot
            self._plot_confusion_matrix(y_test, y_pred)
            
            # Create feature importance plot if using Random Forest
            if self.model_type == 'rf':
                self._plot_feature_importance(X.columns)
            
            # Save model
            model_path = f'models/audio_{self.model_type}_model.joblib'
            joblib.dump(self.model, model_path)
            logger.info(f"Model saved to {model_path}")
            
        except Exception as e:
            logger.error(f"Error training model: {str(e)}")
            raise
    
    def _plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """
        Create and save confusion matrix plot.
        
        Args:
            y_true (np.ndarray): True labels
            y_pred (np.ndarray): Predicted labels
        """
        try:
            cm = confusion_matrix(y_true, y_pred)
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Confusion Matrix - {self.model_type.upper()}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            
            plot_path = f'models/plots/confusion_matrix_{self.model_type}.png'
            plt.savefig(plot_path)
            plt.close()
            
            logger.info(f"Confusion matrix plot saved to {plot_path}")
            
        except Exception as e:
            logger.error(f"Error creating confusion matrix plot: {str(e)}")
    
    def _plot_feature_importance(self, feature_names: np.ndarray) -> None:
        """
        Create and save feature importance plot for Random Forest model.
        
        Args:
            feature_names (np.ndarray): Names of features
        """
        try:
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            plt.figure(figsize=(10, 6))
            plt.title('Top 10 Feature Importances')
            plt.bar(range(10), importances[indices[:10]])
            plt.xticks(range(10), [feature_names[i] for i in indices[:10]], rotation=45, ha='right')
            plt.tight_layout()
            
            plot_path = 'models/plots/feature_importance_rf.png'
            plt.savefig(plot_path)
            plt.close()
            
            logger.info(f"Feature importance plot saved to {plot_path}")
            
            # Log top 10 features
            logger.info("\nTop 10 Feature Importances:")
            for i in range(10):
                logger.info(f"{feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
                
        except Exception as e:
            logger.error(f"Error creating feature importance plot: {str(e)}")

def main():
    """
    Main function to train both model types.
    """
    try:
        # Train Logistic Regression model
        logger.info("\nTraining Logistic Regression model...")
        lr_trainer = AudioModelTrainer(model_type='lr')
        X, y = lr_trainer.load_data()
        lr_trainer.train_model(X, y)
        
        # Train Random Forest model
        logger.info("\nTraining Random Forest model...")
        rf_trainer = AudioModelTrainer(model_type='rf')
        rf_trainer.train_model(X, y)
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        raise

if __name__ == "__main__":
    main() 