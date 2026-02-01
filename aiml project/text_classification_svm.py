"""
Text Classification using Support Vector Machines (SVM)
======================================================

This project implements a complete end-to-end text classification system using SVM
with comprehensive preprocessing, feature extraction, hyperparameter tuning, and evaluation.

Author: ML Engineer
Date: January 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

class TextClassificationSVM:
    """
    A comprehensive text classification system using Support Vector Machines.
    
    This class handles the complete pipeline from data loading to model evaluation,
    including preprocessing, feature extraction, hyperparameter tuning, and comparison
    with other algorithms.
    """
    
    def __init__(self):
        """Initialize the text classification system."""
        self.stop_words = set(stopwords.words('english'))
        self.vectorizers = {}
        self.models = {}
        self.results = {}
        
    def load_data(self, categories=None):
        """
        Load the 20 Newsgroups dataset for text classification.
        
        Args:
            categories (list): List of categories to include. If None, uses a subset.
            
        Returns:
            tuple: Training and testing data with labels
        """
        print("=" * 60)
        print("1. LOADING DATA")
        print("=" * 60)
        
        # Use a subset of categories for faster processing and clearer results
        if categories is None:
            categories = [
                'alt.atheism',
                'soc.religion.christian', 
                'comp.graphics',
                'sci.med',
                'rec.sport.baseball'
            ]
        
        print(f"Loading categories: {categories}")
        
        # Load training data
        train_data = fetch_20newsgroups(
            subset='train',
            categories=categories,
            shuffle=True,
            random_state=42,
            remove=('headers', 'footers', 'quotes')
        )
        
        # Load test data
        test_data = fetch_20newsgroups(
            subset='test',
            categories=categories,
            shuffle=True,
            random_state=42,
            remove=('headers', 'footers', 'quotes')
        )
        
        print(f"Training samples: {len(train_data.data)}")
        print(f"Testing samples: {len(test_data.data)}")
        print(f"Number of categories: {len(categories)}")
        print(f"Category names: {train_data.target_names}")
        
        return train_data, test_data
    
    def preprocess_text(self, text):
        """
        Comprehensive text preprocessing pipeline.
        
        Args:
            text (str): Raw text to preprocess
            
        Returns:
            str: Cleaned and preprocessed text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove punctuation and special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Remove stopwords and short words
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        
        return ' '.join(tokens)
    
    def preprocess_data(self, train_data, test_data):
        """
        Apply preprocessing to the entire dataset.
        
        Args:
            train_data: Training dataset
            test_data: Testing dataset
            
        Returns:
            tuple: Preprocessed training and testing texts with labels
        """
        print("\n" + "=" * 60)
        print("2. DATA PREPROCESSING")
        print("=" * 60)
        
        print("Applying text preprocessing pipeline:")
        print("- Converting to lowercase")
        print("- Removing URLs and email addresses")
        print("- Removing punctuation and special characters")
        print("- Tokenization")
        print("- Removing stopwords and short words")
        
        # Preprocess training data
        print(f"\nPreprocessing {len(train_data.data)} training samples...")
        X_train_text = [self.preprocess_text(text) for text in train_data.data]
        y_train = train_data.target
        
        # Preprocess testing data
        print(f"Preprocessing {len(test_data.data)} testing samples...")
        X_test_text = [self.preprocess_text(text) for text in test_data.data]
        y_test = test_data.target
        
        # Show example of preprocessing
        print(f"\nExample preprocessing:")
        print(f"Original: {train_data.data[0][:200]}...")
        print(f"Preprocessed: {X_train_text[0][:200]}...")
        
        return X_train_text, X_test_text, y_train, y_test, train_data.target_names
    
    def extract_features(self, X_train_text, X_test_text):
        """
        Extract features using both Bag of Words and TF-IDF approaches.
        
        Args:
            X_train_text (list): Preprocessed training texts
            X_test_text (list): Preprocessed testing texts
            
        Returns:
            dict: Dictionary containing different feature representations
        """
        print("\n" + "=" * 60)
        print("3. FEATURE EXTRACTION")
        print("=" * 60)
        
        features = {}
        
        # Bag of Words (CountVectorizer)
        print("Extracting Bag of Words features...")
        count_vectorizer = CountVectorizer(
            max_features=5000,  # Limit vocabulary size
            min_df=2,          # Ignore terms that appear in less than 2 documents
            max_df=0.8,        # Ignore terms that appear in more than 80% of documents
            ngram_range=(1, 2) # Include unigrams and bigrams
        )
        
        X_train_bow = count_vectorizer.fit_transform(X_train_text)
        X_test_bow = count_vectorizer.transform(X_test_text)
        
        features['bow'] = {
            'X_train': X_train_bow,
            'X_test': X_test_bow,
            'vectorizer': count_vectorizer,
            'name': 'Bag of Words'
        }
        
        print(f"BoW feature matrix shape: {X_train_bow.shape}")
        print(f"Vocabulary size: {len(count_vectorizer.vocabulary_)}")
        
        # TF-IDF (TfidfVectorizer)
        print("\nExtracting TF-IDF features...")
        tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,  # Limit vocabulary size
            min_df=2,          # Ignore terms that appear in less than 2 documents
            max_df=0.8,        # Ignore terms that appear in more than 80% of documents
            ngram_range=(1, 2), # Include unigrams and bigrams
            sublinear_tf=True  # Apply sublinear tf scaling
        )
        
        X_train_tfidf = tfidf_vectorizer.fit_transform(X_train_text)
        X_test_tfidf = tfidf_vectorizer.transform(X_test_text)
        
        features['tfidf'] = {
            'X_train': X_train_tfidf,
            'X_test': X_test_tfidf,
            'vectorizer': tfidf_vectorizer,
            'name': 'TF-IDF'
        }
        
        print(f"TF-IDF feature matrix shape: {X_train_tfidf.shape}")
        print(f"Vocabulary size: {len(tfidf_vectorizer.vocabulary_)}")
        
        # Show top features for each method
        self._show_top_features(count_vectorizer, "Bag of Words")
        self._show_top_features(tfidf_vectorizer, "TF-IDF")
        
        return features
    
    def _show_top_features(self, vectorizer, method_name):
        """Display top features from vectorizer."""
        feature_names = vectorizer.get_feature_names_out()
        print(f"\nTop 10 features from {method_name}:")
        print(", ".join(feature_names[:10]))
    
    def train_svm_models(self, features, y_train, target_names):
        """
        Train SVM models with different kernels.
        
        Args:
            features (dict): Feature representations
            y_train (array): Training labels
            target_names (list): Category names
            
        Returns:
            dict: Trained SVM models
        """
        print("\n" + "=" * 60)
        print("4. SVM MODEL TRAINING")
        print("=" * 60)
        
        # Define different SVM kernels to test
        kernels = {
            'linear': {'kernel': 'linear', 'C': 1.0},
            'rbf': {'kernel': 'rbf', 'C': 1.0, 'gamma': 'scale'},
            'poly': {'kernel': 'poly', 'C': 1.0, 'degree': 3, 'gamma': 'scale'}
        }
        
        svm_models = {}
        
        for feature_type, feature_data in features.items():
            print(f"\nTraining SVM models with {feature_data['name']} features...")
            svm_models[feature_type] = {}
            
            X_train = feature_data['X_train']
            
            for kernel_name, params in kernels.items():
                print(f"  Training SVM with {kernel_name} kernel...")
                
                # Create and train SVM model
                svm_model = SVC(**params, random_state=42)
                svm_model.fit(X_train, y_train)
                
                svm_models[feature_type][kernel_name] = svm_model
                
                # Calculate training accuracy
                train_pred = svm_model.predict(X_train)
                train_accuracy = accuracy_score(y_train, train_pred)
                print(f"    Training accuracy: {train_accuracy:.4f}")
        
        return svm_models
    
    def hyperparameter_tuning(self, features, y_train):
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            features (dict): Feature representations
            y_train (array): Training labels
            
        Returns:
            dict: Best models after hyperparameter tuning
        """
        print("\n" + "=" * 60)
        print("5. HYPERPARAMETER TUNING")
        print("=" * 60)
        
        # Define parameter grids for different kernels
        param_grids = {
            'linear': {
                'C': [0.1, 1, 10, 100]
            },
            'rbf': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
            },
            'poly': {
                'C': [0.1, 1, 10],
                'degree': [2, 3, 4],
                'gamma': ['scale', 'auto', 0.01, 0.1]
            }
        }
        
        best_models = {}
        
        for feature_type, feature_data in features.items():
            print(f"\nTuning hyperparameters for {feature_data['name']} features...")
            best_models[feature_type] = {}
            
            X_train = feature_data['X_train']
            
            for kernel_name, param_grid in param_grids.items():
                print(f"  Tuning {kernel_name} kernel...")
                
                # Add kernel to parameter grid
                param_grid_with_kernel = param_grid.copy()
                param_grid_with_kernel['kernel'] = [kernel_name]
                
                # Perform grid search with cross-validation
                grid_search = GridSearchCV(
                    SVC(random_state=42),
                    param_grid_with_kernel,
                    cv=5,
                    scoring='accuracy',
                    n_jobs=-1,
                    verbose=0
                )
                
                grid_search.fit(X_train, y_train)
                
                best_models[feature_type][kernel_name] = {
                    'model': grid_search.best_estimator_,
                    'best_params': grid_search.best_params_,
                    'best_score': grid_search.best_score_,
                    'cv_results': grid_search.cv_results_
                }
                
                print(f"    Best parameters: {grid_search.best_params_}")
                print(f"    Best CV score: {grid_search.best_score_:.4f}")
        
        return best_models
    
    def evaluate_models(self, best_models, features, y_test, target_names):
        """
        Comprehensive evaluation of all trained models.
        
        Args:
            best_models (dict): Best models after hyperparameter tuning
            features (dict): Feature representations
            y_test (array): Testing labels
            target_names (list): Category names
            
        Returns:
            dict: Evaluation results for all models
        """
        print("\n" + "=" * 60)
        print("6. MODEL EVALUATION")
        print("=" * 60)
        
        evaluation_results = {}
        
        for feature_type, feature_data in features.items():
            print(f"\nEvaluating models with {feature_data['name']} features...")
            evaluation_results[feature_type] = {}
            
            X_test = feature_data['X_test']
            
            for kernel_name, model_data in best_models[feature_type].items():
                print(f"\n  {kernel_name.upper()} Kernel Results:")
                print(f"  {'-' * 30}")
                
                model = model_data['model']
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted')
                recall = recall_score(y_test, y_pred, average='weighted')
                f1 = f1_score(y_test, y_pred, average='weighted')
                
                # Store results
                evaluation_results[feature_type][kernel_name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'predictions': y_pred,
                    'best_params': model_data['best_params'],
                    'cv_score': model_data['best_score']
                }
                
                # Print metrics
                print(f"  Accuracy:  {accuracy:.4f}")
                print(f"  Precision: {precision:.4f}")
                print(f"  Recall:    {recall:.4f}")
                print(f"  F1-Score:  {f1:.4f}")
                
                # Print classification report
                print(f"\n  Classification Report:")
                print(classification_report(y_test, y_pred, target_names=target_names))
                
                # Print confusion matrix
                print(f"  Confusion Matrix:")
                cm = confusion_matrix(y_test, y_pred)
                print(cm)
        
        return evaluation_results
    
    def train_random_forest(self, features, y_train, y_test):
        """
        Train Random Forest classifier for comparison.
        
        Args:
            features (dict): Feature representations
            y_train (array): Training labels
            y_test (array): Testing labels
            
        Returns:
            dict: Random Forest results
        """
        print("\n" + "=" * 60)
        print("7. RANDOM FOREST COMPARISON")
        print("=" * 60)
        
        rf_results = {}
        
        for feature_type, feature_data in features.items():
            print(f"\nTraining Random Forest with {feature_data['name']} features...")
            
            X_train = feature_data['X_train']
            X_test = feature_data['X_test']
            
            # Hyperparameter tuning for Random Forest
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            
            grid_search = GridSearchCV(
                RandomForestClassifier(random_state=42),
                param_grid,
                cv=3,  # Reduced CV folds for faster execution
                scoring='accuracy',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X_train, y_train)
            
            # Make predictions
            y_pred = grid_search.best_estimator_.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            rf_results[feature_type] = {
                'model': grid_search.best_estimator_,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'best_params': grid_search.best_params_,
                'cv_score': grid_search.best_score_
            }
            
            print(f"  Best parameters: {grid_search.best_params_}")
            print(f"  Best CV score: {grid_search.best_score_:.4f}")
            print(f"  Test Accuracy: {accuracy:.4f}")
            print(f"  Test Precision: {precision:.4f}")
            print(f"  Test Recall: {recall:.4f}")
            print(f"  Test F1-Score: {f1:.4f}")
        
        return rf_results
    
    def compare_models(self, svm_results, rf_results):
        """
        Create a comprehensive comparison between SVM and Random Forest models.
        
        Args:
            svm_results (dict): SVM evaluation results
            rf_results (dict): Random Forest results
        """
        print("\n" + "=" * 60)
        print("8. MODEL COMPARISON")
        print("=" * 60)
        
        # Create comparison table
        comparison_data = []
        
        for feature_type in svm_results.keys():
            feature_name = "BoW" if feature_type == "bow" else "TF-IDF"
            
            # Add Random Forest results
            rf_data = rf_results[feature_type]
            comparison_data.append({
                'Feature': feature_name,
                'Model': 'Random Forest',
                'Accuracy': rf_data['accuracy'],
                'Precision': rf_data['precision'],
                'Recall': rf_data['recall'],
                'F1-Score': rf_data['f1_score']
            })
            
            # Add SVM results for each kernel
            for kernel_name, svm_data in svm_results[feature_type].items():
                comparison_data.append({
                    'Feature': feature_name,
                    'Model': f'SVM ({kernel_name})',
                    'Accuracy': svm_data['accuracy'],
                    'Precision': svm_data['precision'],
                    'Recall': svm_data['recall'],
                    'F1-Score': svm_data['f1_score']
                })
        
        # Create DataFrame for better visualization
        comparison_df = pd.DataFrame(comparison_data)
        
        print("Performance Comparison Table:")
        print("=" * 80)
        print(comparison_df.to_string(index=False, float_format='%.4f'))
        
        # Find best performing model
        best_model_idx = comparison_df['F1-Score'].idxmax()
        best_model = comparison_df.iloc[best_model_idx]
        
        print(f"\nBest Performing Model:")
        print(f"Feature Type: {best_model['Feature']}")
        print(f"Model: {best_model['Model']}")
        print(f"F1-Score: {best_model['F1-Score']:.4f}")
        
        # Analysis and insights
        print("\n" + "=" * 60)
        print("9. ANALYSIS AND INSIGHTS")
        print("=" * 60)
        
        print("\nKey Findings:")
        print("1. Feature Extraction Comparison:")
        
        # Compare BoW vs TF-IDF
        bow_avg = comparison_df[comparison_df['Feature'] == 'BoW']['F1-Score'].mean()
        tfidf_avg = comparison_df[comparison_df['Feature'] == 'TF-IDF']['F1-Score'].mean()
        
        if tfidf_avg > bow_avg:
            print(f"   - TF-IDF features perform better on average (F1: {tfidf_avg:.4f}) than BoW (F1: {bow_avg:.4f})")
            print("   - TF-IDF's term weighting helps identify more discriminative features")
        else:
            print(f"   - BoW features perform better on average (F1: {bow_avg:.4f}) than TF-IDF (F1: {tfidf_avg:.4f})")
            print("   - Simple term frequency may be sufficient for this dataset")
        
        print("\n2. Algorithm Comparison:")
        
        # Compare SVM vs Random Forest
        svm_scores = comparison_df[comparison_df['Model'].str.contains('SVM')]['F1-Score']
        rf_scores = comparison_df[comparison_df['Model'] == 'Random Forest']['F1-Score']
        
        svm_avg = svm_scores.mean()
        rf_avg = rf_scores.mean()
        
        if svm_avg > rf_avg:
            print(f"   - SVM models perform better on average (F1: {svm_avg:.4f}) than Random Forest (F1: {rf_avg:.4f})")
            print("   - SVM's ability to handle high-dimensional sparse text data is advantageous")
            print("   - SVM finds optimal decision boundaries in high-dimensional feature space")
        else:
            print(f"   - Random Forest performs better on average (F1: {rf_avg:.4f}) than SVM (F1: {svm_avg:.4f})")
            print("   - Random Forest's ensemble approach provides better generalization")
            print("   - Random Forest handles feature interactions more effectively")
        
        print("\n3. Kernel Comparison:")
        kernel_performance = {}
        for kernel in ['linear', 'rbf', 'poly']:
            kernel_scores = comparison_df[comparison_df['Model'] == f'SVM ({kernel})']['F1-Score']
            if not kernel_scores.empty:
                kernel_performance[kernel] = kernel_scores.mean()
        
        best_kernel = max(kernel_performance, key=kernel_performance.get)
        print(f"   - Best performing kernel: {best_kernel} (F1: {kernel_performance[best_kernel]:.4f})")
        
        if best_kernel == 'linear':
            print("   - Linear kernel works well, suggesting data is linearly separable")
            print("   - Linear SVM is computationally efficient for text classification")
        elif best_kernel == 'rbf':
            print("   - RBF kernel captures non-linear patterns in the data")
            print("   - RBF kernel provides flexibility in decision boundary shape")
        else:
            print("   - Polynomial kernel captures polynomial relationships between features")
        
        return comparison_df
    
    def run_complete_pipeline(self):
        """
        Execute the complete text classification pipeline.
        
        Returns:
            dict: Complete results from the pipeline
        """
        print("TEXT CLASSIFICATION USING SUPPORT VECTOR MACHINES")
        print("=" * 60)
        print("Complete End-to-End Implementation")
        print("Author: ML Engineer | Date: January 2026")
        print("=" * 60)
        
        # Step 1: Load data
        train_data, test_data = self.load_data()
        
        # Step 2: Preprocess data
        X_train_text, X_test_text, y_train, y_test, target_names = self.preprocess_data(train_data, test_data)
        
        # Step 3: Extract features
        features = self.extract_features(X_train_text, X_test_text)
        
        # Step 4: Train SVM models
        svm_models = self.train_svm_models(features, y_train, target_names)
        
        # Step 5: Hyperparameter tuning
        best_svm_models = self.hyperparameter_tuning(features, y_train)
        
        # Step 6: Evaluate SVM models
        svm_results = self.evaluate_models(best_svm_models, features, y_test, target_names)
        
        # Step 7: Train Random Forest for comparison
        rf_results = self.train_random_forest(features, y_train, y_test)
        
        # Step 8: Compare all models
        comparison_df = self.compare_models(svm_results, rf_results)
        
        # Return complete results
        return {
            'svm_results': svm_results,
            'rf_results': rf_results,
            'comparison': comparison_df,
            'target_names': target_names,
            'features': features
        }


def main():
    """
    Main function to run the text classification project.
    """
    # Create text classification system
    classifier = TextClassificationSVM()
    
    # Run complete pipeline
    results = classifier.run_complete_pipeline()
    
    print("\n" + "=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\nThis project demonstrated:")
    print("✓ Comprehensive text preprocessing")
    print("✓ Feature extraction using BoW and TF-IDF")
    print("✓ SVM implementation with multiple kernels")
    print("✓ Hyperparameter tuning with GridSearchCV")
    print("✓ Comprehensive model evaluation")
    print("✓ Comparison with Random Forest")
    print("✓ Detailed analysis and insights")
    
    return results


if __name__ == "__main__":
    # Run the complete text classification project
    results = main()