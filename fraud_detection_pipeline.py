#!/usr/bin/env python3
"""
Fraud Detection Pipeline for Elliptic++ Dataset
===============================================

A comprehensive machine learning pipeline for cryptocurrency wallet fraud detection
using behavioral, transactional, temporal, and graph-based features.

Author: ML Assistant
Date: 2024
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
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                           precision_recall_curve, roc_curve, f1_score, precision_score, 
                           recall_score, accuracy_score)
from sklearn.inspection import permutation_importance

# Imbalanced Learning
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Advanced ML Libraries
import xgboost as xgb
import lightgbm as lgb

# SHAP for feature importance
import shap

# Statistical Analysis
from scipy import stats
from scipy.stats import skew, kurtosis

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class FraudDetectionPipeline:
    """
    A comprehensive fraud detection pipeline for cryptocurrency wallet analysis.
    """
    
    def __init__(self, data_path=None):
        """
        Initialize the fraud detection pipeline.
        
        Args:
            data_path (str): Path to the dataset CSV file
        """
        self.data_path = data_path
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
        self.feature_importance = {}
        
        # Create results directory
        self.results_dir = Path('/workspace/fraud_detection_results')
        self.results_dir.mkdir(exist_ok=True)
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize the machine learning models for comparison."""
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
            'SVM': SVC(random_state=42, probability=True),
            'LightGBM': lgb.LGBMClassifier(random_state=42, verbose=-1),
            'Neural Network': MLPClassifier(random_state=42, max_iter=500)
        }
    
    def load_data(self, data_path=None):
        """
        Load the dataset and perform initial preprocessing.
        
        Args:
            data_path (str): Path to the CSV file
        """
        if data_path:
            self.data_path = data_path
        
        if not self.data_path:
            raise ValueError("Data path must be provided")
        
        print("Loading dataset...")
        try:
            self.raw_data = pd.read_csv(self.data_path)
            print(f"Dataset loaded successfully. Shape: {self.raw_data.shape}")
            
            # Display basic info about the dataset
            print("\nDataset Info:")
            print(self.raw_data.info())
            print(f"\nClass distribution:")
            print(self.raw_data['class'].value_counts())
            
        except FileNotFoundError:
            print(f"Dataset file not found at {self.data_path}")
            print("Creating a sample dataset for demonstration...")
            self._create_sample_data()
        
        # Remove unknown labels (class = 3)
        if 'class' in self.raw_data.columns:
            initial_shape = self.raw_data.shape
            self.raw_data = self.raw_data[self.raw_data['class'] != 3].copy()
            print(f"Removed {initial_shape[0] - self.raw_data.shape[0]} rows with unknown labels")
            
            # Convert class labels: 1 = fraudulent, 2 = legitimate -> 1 = fraudulent, 0 = legitimate
            # For sample data, classes are already 0 and 1, so only map if we have 2s
            if 2 in self.raw_data['class'].values:
                self.raw_data['class'] = self.raw_data['class'].map({1: 1, 2: 0})
            
            print(f"Final class distribution after preprocessing:")
            print(self.raw_data['class'].value_counts())
    
    def _create_sample_data(self):
        """Create a sample dataset for demonstration purposes."""
        np.random.seed(42)
        n_samples = 10000
        n_features = 20
        
        # Create feature names similar to Elliptic++ dataset
        feature_names = [
            'local_feature_1', 'local_feature_2', 'local_feature_3', 'local_feature_4',
            'aggregated_feature_1', 'aggregated_feature_2', 'aggregated_feature_3', 'aggregated_feature_4',
            'temporal_feature_1', 'temporal_feature_2', 'temporal_feature_3', 'temporal_feature_4',
            'graph_feature_1', 'graph_feature_2', 'graph_feature_3', 'graph_feature_4',
            'behavioral_feature_1', 'behavioral_feature_2', 'behavioral_feature_3', 'behavioral_feature_4'
        ]
        
        # Generate synthetic data
        data = np.random.randn(n_samples, n_features)
        
        # Create class imbalance (10% fraudulent)
        classes = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
        
        # Make fraudulent transactions have different patterns
        fraud_mask = classes == 1
        data[fraud_mask] += np.random.randn(fraud_mask.sum(), n_features) * 2
        
        # Create DataFrame
        df = pd.DataFrame(data, columns=feature_names)
        df['class'] = classes
        df['address'] = [f'wallet_{i}' for i in range(n_samples)]
        df['Time step'] = np.random.randint(1, 50, n_samples)
        
        # Ensure we have both classes
        if len(np.unique(classes)) < 2:
            # Force some samples to be fraudulent if we don't have both classes
            fraud_indices = np.random.choice(n_samples, size=int(n_samples * 0.1), replace=False)
            df.loc[fraud_indices, 'class'] = 1
        
        self.raw_data = df
        print(f"Sample dataset created. Shape: {self.raw_data.shape}")
    
    def preprocess_data(self):
        """
        Preprocess the data: clean, transform, and prepare for modeling.
        """
        print("\nStarting data preprocessing...")
        
        # Copy data for processing
        self.processed_data = self.raw_data.copy()
        
        # Drop identifier columns
        id_columns = ['address', 'Time step']
        existing_id_cols = [col for col in id_columns if col in self.processed_data.columns]
        if existing_id_cols:
            self.processed_data = self.processed_data.drop(columns=existing_id_cols)
            print(f"Dropped identifier columns: {existing_id_cols}")
        
        # Separate features and target
        X = self.processed_data.drop('class', axis=1)
        y = self.processed_data['class']
        
        # Handle missing values
        missing_counts = X.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"Found {missing_counts.sum()} missing values")
            # Fill with median for numeric columns
            X = X.fillna(X.median())
        
        # Feature scaling
        print("Applying feature scaling...")
        self.scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # Store processed data
        self.processed_data = pd.concat([X_scaled, y], axis=1)
        
        print(f"Preprocessing completed. Final shape: {self.processed_data.shape}")
        
        return X_scaled, y
    
    def exploratory_data_analysis(self):
        """
        Perform comprehensive exploratory data analysis.
        """
        print("\nPerforming Exploratory Data Analysis...")
        
        if self.processed_data is None:
            raise ValueError("Data must be preprocessed first")
        
        # Separate features and target
        X = self.processed_data.drop('class', axis=1)
        y = self.processed_data['class']
        
        # Create EDA plots directory
        eda_dir = self.results_dir / 'eda_plots'
        eda_dir.mkdir(exist_ok=True)
        
        # 1. Class distribution
        plt.figure(figsize=(10, 6))
        
        plt.subplot(1, 2, 1)
        y.value_counts().plot(kind='bar')
        plt.title('Class Distribution')
        plt.xlabel('Class (0: Legitimate, 1: Fraudulent)')
        plt.ylabel('Count')
        plt.xticks(rotation=0)
        
        plt.subplot(1, 2, 2)
        y.value_counts(normalize=True).plot(kind='pie', autopct='%1.1f%%')
        plt.title('Class Distribution (%)')
        plt.ylabel('')
        
        plt.tight_layout()
        plt.savefig(eda_dir / 'class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Feature distributions for top features
        n_features_to_plot = min(8, len(X.columns))
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        
        for i, feature in enumerate(X.columns[:n_features_to_plot]):
            for class_label in [0, 1]:
                data_subset = X[y == class_label][feature]
                axes[i].hist(data_subset, alpha=0.7, bins=30, 
                           label=f'Class {class_label}', density=True)
            
            axes[i].set_title(f'{feature}')
            axes[i].legend()
            axes[i].set_xlabel('Value')
            axes[i].set_ylabel('Density')
        
        plt.tight_layout()
        plt.savefig(eda_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Correlation heatmap
        plt.figure(figsize=(15, 12))
        correlation_matrix = X.corr()
        
        # Plot heatmap
        sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0,
                   square=True, linewidths=0.1)
        plt.title('Feature Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(eda_dir / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 4. Statistical summary
        stats_summary = {
            'feature_stats': X.describe().to_dict(),
            'class_distribution': y.value_counts().to_dict(),
            'class_proportions': y.value_counts(normalize=True).to_dict(),
            'missing_values': X.isnull().sum().to_dict(),
            'skewness': X.skew().to_dict(),
            'kurtosis': X.kurtosis().to_dict()
        }
        
        # Save statistical summary
        with open(self.results_dir / 'statistical_summary.json', 'w') as f:
            json.dump(stats_summary, f, indent=2, default=str)
        
        print("EDA completed. Plots and statistics saved to results directory.")
        
        # Print key insights
        print(f"\nKey Insights:")
        print(f"- Dataset shape: {self.processed_data.shape}")
        class_counts = y.value_counts()
        if len(class_counts) >= 2:
            print(f"- Class imbalance ratio: {class_counts.iloc[0]/class_counts.iloc[1]:.2f}:1 (legitimate:fraudulent)")
        else:
            print(f"- Only one class present in the data")
        print(f"- Number of features: {len(X.columns)}")
        print(f"- Features with high skewness (>2): {sum(abs(X.skew()) > 2)}")
        
        return stats_summary
    
    def handle_class_imbalance(self, X, y):
        """
        Handle class imbalance using SMOTE.
        
        Args:
            X: Features
            y: Target variable
            
        Returns:
            X_resampled, y_resampled: Balanced dataset
        """
        print("\nHandling class imbalance with SMOTE...")
        
        print(f"Original class distribution:")
        print(pd.Series(y).value_counts())
        
        # Apply SMOTE
        smote = SMOTE(random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        print(f"After SMOTE class distribution:")
        print(pd.Series(y_resampled).value_counts())
        
        return X_resampled, y_resampled
    
    def train_test_split_data(self, X, y, test_size=0.2):
        """
        Split data into training and testing sets.
        
        Args:
            X: Features
            y: Target variable
            test_size: Proportion of test set
        """
        print(f"\nSplitting data into train/test sets ({int((1-test_size)*100)}/{int(test_size*100)})...")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Test set shape: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_models(self):
        """
        Train and compare multiple machine learning models using cross-validation.
        """
        print("\nTraining and comparing models...")
        
        if self.X_train is None:
            raise ValueError("Data must be split first")
        
        # Handle class imbalance on training data
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(
            self.X_train, self.y_train
        )
        
        # Cross-validation setup
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        # Metrics to track
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        for model_name, model in self.models.items():
            print(f"\nTraining {model_name}...")
            
            model_scores = {}
            
            # Perform cross-validation for each metric
            for metric in metrics:
                scores = cross_val_score(
                    model, X_train_balanced, y_train_balanced, 
                    cv=cv, scoring=metric, n_jobs=-1
                )
                model_scores[metric] = {
                    'mean': scores.mean(),
                    'std': scores.std(),
                    'scores': scores.tolist()
                }
            
            self.model_results[model_name] = model_scores
            
            # Fit the model on full training data
            model.fit(X_train_balanced, y_train_balanced)
            
            print(f"{model_name} - F1 Score: {model_scores['f1']['mean']:.4f} (±{model_scores['f1']['std']:.4f})")
        
        # Create comparison plot
        self._plot_model_comparison()
        
        print("\nModel training completed!")
    
    def _plot_model_comparison(self):
        """Plot model comparison results."""
        # Extract F1 scores for comparison
        model_names = list(self.model_results.keys())
        f1_means = [self.model_results[name]['f1']['mean'] for name in model_names]
        f1_stds = [self.model_results[name]['f1']['std'] for name in model_names]
        
        # Create comparison plot
        plt.figure(figsize=(12, 8))
        
        # F1 Score comparison
        plt.subplot(2, 2, 1)
        bars = plt.bar(model_names, f1_means, yerr=f1_stds, capsize=5)
        plt.title('Model Comparison - F1 Score')
        plt.ylabel('F1 Score')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # ROC-AUC comparison
        plt.subplot(2, 2, 2)
        roc_means = [self.model_results[name]['roc_auc']['mean'] for name in model_names]
        roc_stds = [self.model_results[name]['roc_auc']['std'] for name in model_names]
        plt.bar(model_names, roc_means, yerr=roc_stds, capsize=5, color='orange')
        plt.title('Model Comparison - ROC-AUC')
        plt.ylabel('ROC-AUC')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # Precision comparison
        plt.subplot(2, 2, 3)
        prec_means = [self.model_results[name]['precision']['mean'] for name in model_names]
        prec_stds = [self.model_results[name]['precision']['std'] for name in model_names]
        plt.bar(model_names, prec_means, yerr=prec_stds, capsize=5, color='green')
        plt.title('Model Comparison - Precision')
        plt.ylabel('Precision')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # Recall comparison
        plt.subplot(2, 2, 4)
        rec_means = [self.model_results[name]['recall']['mean'] for name in model_names]
        rec_stds = [self.model_results[name]['recall']['std'] for name in model_names]
        plt.bar(model_names, rec_means, yerr=rec_stds, capsize=5, color='red')
        plt.title('Model Comparison - Recall')
        plt.ylabel('Recall')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def hyperparameter_tuning(self, top_n=2):
        """
        Perform hyperparameter tuning on the top performing models.
        
        Args:
            top_n: Number of top models to tune
        """
        print(f"\nPerforming hyperparameter tuning on top {top_n} models...")
        
        # Get top models based on F1 score
        model_f1_scores = {
            name: results['f1']['mean'] 
            for name, results in self.model_results.items()
        }
        top_models = sorted(model_f1_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        print(f"Top {top_n} models for tuning: {[name for name, _ in top_models]}")
        
        # Define parameter grids
        param_grids = {
            'Random Forest': {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'XGBoost': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 10],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0]
            },
            'LightGBM': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 10],
                'learning_rate': [0.01, 0.1, 0.2],
                'num_leaves': [31, 50, 100]
            },
            'Logistic Regression': {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'SVM': {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            },
            'Neural Network': {
                'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive']
            }
        }
        
        # Handle class imbalance for tuning
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(
            self.X_train, self.y_train
        )
        
        tuned_models = {}
        
        for model_name, _ in top_models:
            if model_name in param_grids:
                print(f"\nTuning {model_name}...")
                
                # Get base model
                base_model = self.models[model_name]
                
                # Perform grid search
                grid_search = GridSearchCV(
                    base_model, param_grids[model_name],
                    cv=3, scoring='f1', n_jobs=-1, verbose=1
                )
                
                grid_search.fit(X_train_balanced, y_train_balanced)
                
                tuned_models[model_name] = {
                    'model': grid_search.best_estimator_,
                    'best_params': grid_search.best_params_,
                    'best_score': grid_search.best_score_
                }
                
                print(f"Best parameters for {model_name}: {grid_search.best_params_}")
                print(f"Best CV F1 score: {grid_search.best_score_:.4f}")
        
        self.tuned_models = tuned_models
        return tuned_models
    
    def select_best_model(self):
        """
        Select the best performing model and train it on the full dataset.
        """
        print("\nSelecting best model and training on full dataset...")
        
        if not hasattr(self, 'tuned_models'):
            # If no tuning was done, select based on CV results
            model_f1_scores = {
                name: results['f1']['mean'] 
                for name, results in self.model_results.items()
            }
            best_model_name = max(model_f1_scores, key=model_f1_scores.get)
            self.best_model = self.models[best_model_name]
            print(f"Selected {best_model_name} (no hyperparameter tuning)")
        else:
            # Select best tuned model
            tuned_scores = {
                name: info['best_score'] 
                for name, info in self.tuned_models.items()
            }
            best_model_name = max(tuned_scores, key=tuned_scores.get)
            self.best_model = self.tuned_models[best_model_name]['model']
            print(f"Selected {best_model_name} with tuned hyperparameters")
        
        # Train on balanced training data
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(
            self.X_train, self.y_train
        )
        
        self.best_model.fit(X_train_balanced, y_train_balanced)
        
        return self.best_model, best_model_name
    
    def evaluate_final_model(self):
        """
        Evaluate the final model on the test set.
        """
        print("\nEvaluating final model on test set...")
        
        if self.best_model is None:
            raise ValueError("Best model must be selected first")
        
        # Make predictions
        y_pred = self.best_model.predict(self.X_test)
        y_pred_proba = self.best_model.predict_proba(self.X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        
        # Print results
        print(f"\nFinal Model Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        
        # Classification report
        print(f"\nDetailed Classification Report:")
        print(classification_report(self.y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        # Plot confusion matrix and ROC curve
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Confusion Matrix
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
        plt.savefig(self.results_dir / 'final_model_evaluation.png', dpi=300, bbox_inches='tight')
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
        
        with open(self.results_dir / 'final_model_results.json', 'w') as f:
            json.dump(final_results, f, indent=2, default=str)
        
        return final_results
    
    def analyze_feature_importance(self):
        """
        Analyze feature importance using multiple methods.
        """
        print("\nAnalyzing feature importance...")
        
        if self.best_model is None:
            raise ValueError("Best model must be selected first")
        
        feature_names = self.X_train.columns.tolist()
        
        # Method 1: Model-specific feature importance
        if hasattr(self.best_model, 'feature_importances_'):
            model_importance = self.best_model.feature_importances_
            self.feature_importance['model_specific'] = dict(zip(feature_names, model_importance))
        elif hasattr(self.best_model, 'coef_'):
            model_importance = abs(self.best_model.coef_[0])
            self.feature_importance['model_specific'] = dict(zip(feature_names, model_importance))
        
        # Method 2: Permutation importance
        print("Computing permutation importance...")
        perm_importance = permutation_importance(
            self.best_model, self.X_test, self.y_test, 
            n_repeats=10, random_state=42, n_jobs=-1
        )
        self.feature_importance['permutation'] = dict(zip(feature_names, perm_importance.importances_mean))
        
        # Method 3: SHAP values (if possible)
        try:
            print("Computing SHAP values...")
            explainer = shap.Explainer(self.best_model, self.X_train.sample(100))
            shap_values = explainer(self.X_test.sample(100))
            shap_importance = np.abs(shap_values.values).mean(0)
            self.feature_importance['shap'] = dict(zip(feature_names, shap_importance))
            
            # Plot SHAP summary
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, self.X_test.sample(100), show=False)
            plt.tight_layout()
            plt.savefig(self.results_dir / 'shap_summary.png', dpi=300, bbox_inches='tight')
            plt.show()
            
        except Exception as e:
            print(f"SHAP analysis failed: {e}")
        
        # Plot feature importance comparison
        self._plot_feature_importance()
        
        # Save feature importance results
        with open(self.results_dir / 'feature_importance.json', 'w') as f:
            json.dump(self.feature_importance, f, indent=2, default=str)
        
        return self.feature_importance
    
    def _plot_feature_importance(self):
        """Plot feature importance results."""
        n_features = 10  # Top 10 features
        
        fig, axes = plt.subplots(1, len(self.feature_importance), figsize=(15, 8))
        if len(self.feature_importance) == 1:
            axes = [axes]
        
        for i, (method, importance_dict) in enumerate(self.feature_importance.items()):
            # Sort features by importance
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
        plt.savefig(self.results_dir / 'feature_importance_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model_and_results(self):
        """
        Save the trained model and all results.
        """
        print("\nSaving model and results...")
        
        # Save the best model
        if self.best_model is not None:
            joblib.dump(self.best_model, self.results_dir / 'best_fraud_detection_model.pkl')
            print("Model saved successfully")
        
        # Save the scaler
        if self.scaler is not None:
            joblib.dump(self.scaler, self.results_dir / 'feature_scaler.pkl')
            print("Scaler saved successfully")
        
        # Save processed data
        if self.processed_data is not None:
            self.processed_data.to_csv(self.results_dir / 'processed_data.csv', index=False)
            print("Processed data saved successfully")
        
        # Save model comparison results
        with open(self.results_dir / 'model_comparison_results.json', 'w') as f:
            json.dump(self.model_results, f, indent=2, default=str)
        
        # Create summary report
        self._create_summary_report()
        
        print(f"All results saved to: {self.results_dir}")
    
    def _create_summary_report(self):
        """Create a comprehensive summary report."""
        report = f"""
# Fraud Detection Pipeline Summary Report
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Dataset Overview
- Original dataset shape: {self.raw_data.shape if self.raw_data is not None else 'N/A'}
- Processed dataset shape: {self.processed_data.shape if self.processed_data is not None else 'N/A'}
- Number of features: {len(self.processed_data.columns) - 1 if self.processed_data is not None else 'N/A'}
- Class distribution: {dict(self.processed_data['class'].value_counts()) if self.processed_data is not None else 'N/A'}

## Model Performance Summary
"""
        
        if self.model_results:
            for model_name, results in self.model_results.items():
                report += f"\n### {model_name}\n"
                report += f"- F1 Score: {results['f1']['mean']:.4f} (±{results['f1']['std']:.4f})\n"
                report += f"- ROC-AUC: {results['roc_auc']['mean']:.4f} (±{results['roc_auc']['std']:.4f})\n"
                report += f"- Precision: {results['precision']['mean']:.4f} (±{results['precision']['std']:.4f})\n"
                report += f"- Recall: {results['recall']['mean']:.4f} (±{results['recall']['std']:.4f})\n"
        
        if hasattr(self, 'tuned_models'):
            report += "\n## Hyperparameter Tuning Results\n"
            for model_name, info in self.tuned_models.items():
                report += f"\n### {model_name}\n"
                report += f"- Best CV F1 Score: {info['best_score']:.4f}\n"
                report += f"- Best Parameters: {info['best_params']}\n"
        
        if self.feature_importance:
            report += "\n## Feature Importance\n"
            for method, importance_dict in self.feature_importance.items():
                sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
                report += f"\n### Top 5 Features ({method.title()})\n"
                for i, (feature, score) in enumerate(sorted_features[:5], 1):
                    report += f"{i}. {feature}: {score:.4f}\n"
        
        report += f"\n## Files Generated\n"
        report += f"- Processed dataset: processed_data.csv\n"
        report += f"- Trained model: best_fraud_detection_model.pkl\n"
        report += f"- Feature scaler: feature_scaler.pkl\n"
        report += f"- Model results: final_model_results.json\n"
        report += f"- Feature importance: feature_importance.json\n"
        report += f"- Statistical summary: statistical_summary.json\n"
        report += f"- EDA plots: eda_plots/\n"
        
        with open(self.results_dir / 'summary_report.md', 'w') as f:
            f.write(report)
    
    def run_complete_pipeline(self, data_path=None):
        """
        Run the complete fraud detection pipeline.
        
        Args:
            data_path (str): Path to the dataset CSV file
        """
        print("="*60)
        print("FRAUD DETECTION PIPELINE")
        print("="*60)
        
        try:
            # Step 1: Load data
            self.load_data(data_path)
            
            # Step 2: Preprocess data
            X, y = self.preprocess_data()
            
            # Step 3: Exploratory Data Analysis
            self.exploratory_data_analysis()
            
            # Step 4: Train/Test Split
            self.train_test_split_data(X, y)
            
            # Step 5: Train models
            self.train_models()
            
            # Step 6: Hyperparameter tuning
            self.hyperparameter_tuning()
            
            # Step 7: Select best model
            self.select_best_model()
            
            # Step 8: Final evaluation
            self.evaluate_final_model()
            
            # Step 9: Feature importance analysis
            self.analyze_feature_importance()
            
            # Step 10: Save results
            self.save_model_and_results()
            
            print("\n" + "="*60)
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*60)
            
        except Exception as e:
            print(f"\nError in pipeline: {e}")
            raise


def main():
    """Main function to run the fraud detection pipeline."""
    # Initialize pipeline
    pipeline = FraudDetectionPipeline()
    
    # Run complete pipeline
    # If dataset exists, provide the path: pipeline.run_complete_pipeline('/workspace/wallets_features_classes_combined.csv')
    pipeline.run_complete_pipeline('/workspace/wallets_features_classes_combined.csv')


if __name__ == "__main__":
    main()