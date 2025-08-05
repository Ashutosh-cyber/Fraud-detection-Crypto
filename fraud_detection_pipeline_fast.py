#!/usr/bin/env python3
"""
Fast Fraud Detection Pipeline for Elliptic++ Dataset
==================================================

A streamlined version of the fraud detection pipeline optimized for speed.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from pathlib import Path
import joblib
import json
from datetime import datetime

# ML Libraries
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                           roc_curve, f1_score, precision_score, 
                           recall_score, accuracy_score)
from sklearn.inspection import permutation_importance

# Imbalanced Learning
from imblearn.over_sampling import SMOTE

# Advanced ML Libraries
import xgboost as xgb
import lightgbm as lgb

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")

class FastFraudDetectionPipeline:
    """
    A streamlined fraud detection pipeline for cryptocurrency wallet analysis.
    """
    
    def __init__(self):
        """Initialize the fraud detection pipeline."""
        self.raw_data = None
        self.processed_data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.models = {}
        self.model_results = {}
        self.best_model = None
        
        # Create results directory
        self.results_dir = Path('/workspace/fraud_detection_results')
        self.results_dir.mkdir(exist_ok=True)
        
        # Initialize models (reduced set for speed)
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize a smaller set of models for faster training."""
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=500),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=50, n_jobs=-1),
            'XGBoost': xgb.XGBClassifier(random_state=42, n_estimators=50, eval_metric='logloss', verbosity=0),
            'LightGBM': lgb.LGBMClassifier(random_state=42, n_estimators=50, verbose=-1, n_jobs=-1)
        }
    
    def create_sample_data(self):
        """Create a sample dataset for demonstration."""
        print("Creating sample dataset for demonstration...")
        np.random.seed(42)
        n_samples = 5000  # Reduced size for speed
        n_features = 15   # Reduced features
        
        # Create feature names
        feature_names = [
            'local_feature_1', 'local_feature_2', 'local_feature_3',
            'aggregated_feature_1', 'aggregated_feature_2', 'aggregated_feature_3',
            'temporal_feature_1', 'temporal_feature_2', 'temporal_feature_3',
            'graph_feature_1', 'graph_feature_2', 'graph_feature_3',
            'behavioral_feature_1', 'behavioral_feature_2', 'behavioral_feature_3'
        ]
        
        # Generate synthetic data
        X = np.random.randn(n_samples, n_features)
        
        # Create class imbalance (15% fraudulent)
        y = np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15])
        
        # Make fraudulent transactions have different patterns
        fraud_mask = y == 1
        X[fraud_mask] += np.random.randn(fraud_mask.sum(), n_features) * 1.5
        
        # Create DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        df['class'] = y
        
        self.raw_data = df
        print(f"Sample dataset created. Shape: {self.raw_data.shape}")
        print(f"Class distribution:\n{pd.Series(y).value_counts()}")
        
        return df
    
    def preprocess_data(self):
        """Preprocess the data."""
        print("\nPreprocessing data...")
        
        # Separate features and target
        X = self.raw_data.drop('class', axis=1)
        y = self.raw_data['class']
        
        # Feature scaling
        self.scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        print(f"Preprocessing completed. Shape: {X_scaled.shape}")
        return X_scaled, y
    
    def train_test_split_data(self, X, y, test_size=0.2):
        """Split data into training and testing sets."""
        print(f"\nSplitting data into train/test sets...")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Test set shape: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def handle_class_imbalance(self, X, y):
        """Handle class imbalance using SMOTE."""
        print("\nApplying SMOTE for class balancing...")
        
        print(f"Original class distribution: {pd.Series(y).value_counts().to_dict()}")
        
        smote = SMOTE(random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        print(f"After SMOTE: {pd.Series(y_resampled).value_counts().to_dict()}")
        
        return X_resampled, y_resampled
    
    def train_models(self):
        """Train and compare models using cross-validation."""
        print("\nTraining models...")
        
        # Handle class imbalance on training data
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(
            self.X_train, self.y_train
        )
        
        # Cross-validation setup (reduced folds for speed)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        
        # Metrics to track
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        for model_name, model in self.models.items():
            print(f"Training {model_name}...")
            
            model_scores = {}
            
            for metric in metrics:
                scores = cross_val_score(
                    model, X_train_balanced, y_train_balanced, 
                    cv=cv, scoring=metric, n_jobs=-1
                )
                model_scores[metric] = {
                    'mean': scores.mean(),
                    'std': scores.std()
                }
            
            self.model_results[model_name] = model_scores
            
            # Fit the model
            model.fit(X_train_balanced, y_train_balanced)
            
            print(f"{model_name} - F1: {model_scores['f1']['mean']:.4f}, ROC-AUC: {model_scores['roc_auc']['mean']:.4f}")
        
        # Plot comparison
        self._plot_model_comparison()
        
        print("\nModel training completed!")
    
    def _plot_model_comparison(self):
        """Plot model comparison results."""
        model_names = list(self.model_results.keys())
        f1_means = [self.model_results[name]['f1']['mean'] for name in model_names]
        roc_means = [self.model_results[name]['roc_auc']['mean'] for name in model_names]
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # F1 Score comparison
        axes[0].bar(model_names, f1_means)
        axes[0].set_title('Model Comparison - F1 Score')
        axes[0].set_ylabel('F1 Score')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(axis='y', alpha=0.3)
        
        # ROC-AUC comparison
        axes[1].bar(model_names, roc_means, color='orange')
        axes[1].set_title('Model Comparison - ROC-AUC')
        axes[1].set_ylabel('ROC-AUC')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / 'fast_model_comparison.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def select_best_model(self):
        """Select the best performing model."""
        print("\nSelecting best model...")
        
        # Select based on F1 score
        model_f1_scores = {
            name: results['f1']['mean'] 
            for name, results in self.model_results.items()
        }
        best_model_name = max(model_f1_scores, key=model_f1_scores.get)
        self.best_model = self.models[best_model_name]
        
        print(f"Selected: {best_model_name} (F1 Score: {model_f1_scores[best_model_name]:.4f})")
        
        # Retrain on balanced data
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(
            self.X_train, self.y_train
        )
        self.best_model.fit(X_train_balanced, y_train_balanced)
        
        return self.best_model, best_model_name
    
    def evaluate_final_model(self):
        """Evaluate the final model on test set."""
        print("\nEvaluating final model...")
        
        # Make predictions
        y_pred = self.best_model.predict(self.X_test)
        y_pred_proba = self.best_model.predict_proba(self.X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        
        print(f"\nFinal Model Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        
        # Classification report
        print(f"\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        # Plot results
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Confusion Matrix')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
        axes[1].plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.4f})')
        axes[1].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('ROC Curve')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / 'fast_final_evaluation.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        # Save results
        final_results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(self.y_test, y_pred, output_dict=True)
        }
        
        with open(self.results_dir / 'fast_final_results.json', 'w') as f:
            json.dump(final_results, f, indent=2, default=str)
        
        return final_results
    
    def analyze_feature_importance(self):
        """Analyze feature importance."""
        print("\nAnalyzing feature importance...")
        
        feature_names = self.X_train.columns.tolist()
        feature_importance = {}
        
        # Model-specific importance
        if hasattr(self.best_model, 'feature_importances_'):
            model_importance = self.best_model.feature_importances_
            feature_importance['model_specific'] = dict(zip(feature_names, model_importance))
        elif hasattr(self.best_model, 'coef_'):
            model_importance = abs(self.best_model.coef_[0])
            feature_importance['model_specific'] = dict(zip(feature_names, model_importance))
        
        # Permutation importance (simplified)
        print("Computing permutation importance...")
        perm_importance = permutation_importance(
            self.best_model, self.X_test, self.y_test, 
            n_repeats=5, random_state=42, n_jobs=-1
        )
        feature_importance['permutation'] = dict(zip(feature_names, perm_importance.importances_mean))
        
        # Plot feature importance
        self._plot_feature_importance(feature_importance)
        
        # Save results
        with open(self.results_dir / 'fast_feature_importance.json', 'w') as f:
            json.dump(feature_importance, f, indent=2, default=str)
        
        return feature_importance
    
    def _plot_feature_importance(self, feature_importance):
        """Plot feature importance results."""
        n_features = 10
        
        fig, axes = plt.subplots(1, len(feature_importance), figsize=(12, 6))
        if len(feature_importance) == 1:
            axes = [axes]
        
        for i, (method, importance_dict) in enumerate(feature_importance.items()):
            sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            top_features = sorted_features[:n_features]
            
            features, scores = zip(*top_features)
            
            axes[i].barh(range(len(features)), scores)
            axes[i].set_yticks(range(len(features)))
            axes[i].set_yticklabels(features)
            axes[i].set_xlabel('Importance Score')
            axes[i].set_title(f'Top {n_features} Features - {method.title()}')
            axes[i].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(self.results_dir / 'fast_feature_importance.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def save_results(self):
        """Save model and results."""
        print("\nSaving results...")
        
        # Save model
        if self.best_model is not None:
            joblib.dump(self.best_model, self.results_dir / 'fast_best_model.pkl')
        
        # Save scaler
        if self.scaler is not None:
            joblib.dump(self.scaler, self.results_dir / 'fast_scaler.pkl')
        
        # Save model comparison results
        with open(self.results_dir / 'fast_model_results.json', 'w') as f:
            json.dump(self.model_results, f, indent=2, default=str)
        
        print(f"Results saved to: {self.results_dir}")
    
    def run_complete_pipeline(self):
        """Run the complete pipeline."""
        print("="*50)
        print("FAST FRAUD DETECTION PIPELINE")
        print("="*50)
        
        try:
            # Create sample data
            self.create_sample_data()
            
            # Preprocess
            X, y = self.preprocess_data()
            
            # Split data
            self.train_test_split_data(X, y)
            
            # Train models
            self.train_models()
            
            # Select best model
            self.select_best_model()
            
            # Evaluate
            self.evaluate_final_model()
            
            # Feature importance
            self.analyze_feature_importance()
            
            # Save results
            self.save_results()
            
            print("\n" + "="*50)
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*50)
            
        except Exception as e:
            print(f"Error in pipeline: {e}")
            raise


def main():
    """Main function."""
    pipeline = FastFraudDetectionPipeline()
    pipeline.run_complete_pipeline()


if __name__ == "__main__":
    main()