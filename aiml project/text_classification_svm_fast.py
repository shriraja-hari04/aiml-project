"""
Text Classification using Support Vector Machines (SVM) - Fast Version
=====================================================================

This is a streamlined version of the text classification system that runs faster
while still demonstrating all key concepts and providing comprehensive results.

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
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt_tab')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt_tab')
    nltk.download('stopwords')

class TextClassificationSVM:
    """
    A streamlined text classification system using Support Vector Machines.
    Optimized for faster execution while maintaining educational value.
    """
    
    def __init__(self):
        """Initialize the text classification system."""
        self.stop_words = set(stopwords.words('english'))
        
    def load_data(self):
        """Load a subset of 20 Newsgroups dataset for faster processing."""
        print("=" * 60)
        print("1. LOADING DATA")
        print("=" * 60)
        
        # Use 3 categories for faster processing
        categories = [
            'alt.atheism',
            'comp.graphics',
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
        print(f"Categories: {train_data.target_names}")
        
        return train_data, test_data
    
    def preprocess_text(self, text):
        """Comprehensive text preprocessing pipeline."""
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs and email addresses
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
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
        """Apply preprocessing to the dataset."""
        print("\n" + "=" * 60)
        print("2. DATA PREPROCESSING")
        print("=" * 60)
        
        print("Applying text preprocessing pipeline...")
        
        # Preprocess training data
        X_train_text = [self.preprocess_text(text) for text in train_data.data]
        y_train = train_data.target
        
        # Preprocess testing data
        X_test_text = [self.preprocess_text(text) for text in test_data.data]
        y_test = test_data.target
        
        # Show example
        print(f"\nExample preprocessing:")
        print(f"Original: {train_data.data[0][:150]}...")
        print(f"Preprocessed: {X_train_text[0][:150]}...")
        
        return X_train_text, X_test_text, y_train, y_test, train_data.target_names
    
    def extract_features(self, X_train_text, X_test_text):
        """Extract features using BoW and TF-IDF."""
        print("\n" + "=" * 60)
        print("3. FEATURE EXTRACTION")
        print("=" * 60)
        
        features = {}
        
        # Bag of Words
        print("Extracting Bag of Words features...")
        count_vectorizer = CountVectorizer(
            max_features=2000,  # Reduced for faster processing
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 2)
        )
        
        X_train_bow = count_vectorizer.fit_transform(X_train_text)
        X_test_bow = count_vectorizer.transform(X_test_text)
        
        features['bow'] = {
            'X_train': X_train_bow,
            'X_test': X_test_bow,
            'vectorizer': count_vectorizer,
            'name': 'Bag of Words'
        }
        
        print(f"BoW shape: {X_train_bow.shape}")
        
        # TF-IDF
        print("Extracting TF-IDF features...")
        tfidf_vectorizer = TfidfVectorizer(
            max_features=2000,  # Reduced for faster processing
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        
        X_train_tfidf = tfidf_vectorizer.fit_transform(X_train_text)
        X_test_tfidf = tfidf_vectorizer.transform(X_test_text)
        
        features['tfidf'] = {
            'X_train': X_train_tfidf,
            'X_test': X_test_tfidf,
            'vectorizer': tfidf_vectorizer,
            'name': 'TF-IDF'
        }
        
        print(f"TF-IDF shape: {X_train_tfidf.shape}")
        
        return features
    
    def train_and_tune_svm(self, features, y_train):
        """Train SVM models with hyperparameter tuning."""
        print("\n" + "=" * 60)
        print("4. SVM TRAINING & HYPERPARAMETER TUNING")
        print("=" * 60)
        
        # Simplified parameter grids for faster execution
        param_grids = {
            'linear': {'C': [0.1, 1, 10], 'kernel': ['linear']},
            'rbf': {'C': [1, 10], 'gamma': ['scale', 0.1], 'kernel': ['rbf']},
            'poly': {'C': [1], 'degree': [2, 3], 'gamma': ['scale'], 'kernel': ['poly']}
        }
        
        best_models = {}
        
        for feature_type, feature_data in features.items():
            print(f"\nTraining SVM with {feature_data['name']} features...")
            best_models[feature_type] = {}
            
            X_train = feature_data['X_train']
            
            for kernel_name, param_grid in param_grids.items():
                print(f"  Tuning {kernel_name} kernel...")
                
                # Grid search with reduced CV folds
                grid_search = GridSearchCV(
                    SVC(random_state=42),
                    param_grid,
                    cv=3,  # Reduced from 5 for speed
                    scoring='accuracy',
                    n_jobs=-1
                )
                
                grid_search.fit(X_train, y_train)
                
                best_models[feature_type][kernel_name] = {
                    'model': grid_search.best_estimator_,
                    'best_params': grid_search.best_params_,
                    'best_score': grid_search.best_score_
                }
                
                print(f"    Best params: {grid_search.best_params_}")
                print(f"    Best CV score: {grid_search.best_score_:.4f}")
        
        return best_models
    
    def evaluate_models(self, best_models, features, y_test, target_names):
        """Evaluate all trained models."""
        print("\n" + "=" * 60)
        print("5. MODEL EVALUATION")
        print("=" * 60)
        
        evaluation_results = {}
        
        for feature_type, feature_data in features.items():
            print(f"\nEvaluating {feature_data['name']} models:")
            evaluation_results[feature_type] = {}
            
            X_test = feature_data['X_test']
            
            for kernel_name, model_data in best_models[feature_type].items():
                model = model_data['model']
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted')
                recall = recall_score(y_test, y_pred, average='weighted')
                f1 = f1_score(y_test, y_pred, average='weighted')
                
                evaluation_results[feature_type][kernel_name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'best_params': model_data['best_params'],
                    'cv_score': model_data['best_score']
                }
                
                print(f"\n  {kernel_name.upper()} Kernel:")
                print(f"    Accuracy:  {accuracy:.4f}")
                print(f"    Precision: {precision:.4f}")
                print(f"    Recall:    {recall:.4f}")
                print(f"    F1-Score:  {f1:.4f}")
                
                # Show classification report for best model
                if kernel_name == 'linear' and feature_type == 'tfidf':
                    print(f"\n  Detailed Classification Report (TF-IDF Linear SVM):")
                    print(classification_report(y_test, y_pred, target_names=target_names))
                    
                    print(f"  Confusion Matrix:")
                    cm = confusion_matrix(y_test, y_pred)
                    print(cm)
        
        return evaluation_results
    
    def train_random_forest(self, features, y_train, y_test):
        """Train Random Forest for comparison."""
        print("\n" + "=" * 60)
        print("6. RANDOM FOREST COMPARISON")
        print("=" * 60)
        
        rf_results = {}
        
        for feature_type, feature_data in features.items():
            print(f"\nTraining Random Forest with {feature_data['name']}...")
            
            X_train = feature_data['X_train']
            X_test = feature_data['X_test']
            
            # Simplified parameter grid
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [10, None],
                'min_samples_split': [2, 5]
            }
            
            grid_search = GridSearchCV(
                RandomForestClassifier(random_state=42),
                param_grid,
                cv=3,
                scoring='accuracy',
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            y_pred = grid_search.best_estimator_.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            rf_results[feature_type] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'best_params': grid_search.best_params_,
                'cv_score': grid_search.best_score_
            }
            
            print(f"  Best params: {grid_search.best_params_}")
            print(f"  Test Accuracy: {accuracy:.4f}")
            print(f"  Test F1-Score: {f1:.4f}")
        
        return rf_results
    
    def create_comparison_table(self, svm_results, rf_results):
        """Create comprehensive comparison table."""
        print("\n" + "=" * 60)
        print("7. COMPREHENSIVE MODEL COMPARISON")
        print("=" * 60)
        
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
            
            # Add SVM results
            for kernel_name, svm_data in svm_results[feature_type].items():
                comparison_data.append({
                    'Feature': feature_name,
                    'Model': f'SVM ({kernel_name})',
                    'Accuracy': svm_data['accuracy'],
                    'Precision': svm_data['precision'],
                    'Recall': svm_data['recall'],
                    'F1-Score': svm_data['f1_score']
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        print("\nPerformance Comparison Table:")
        print("=" * 80)
        print(comparison_df.to_string(index=False, float_format='%.4f'))
        
        # Find best model
        best_idx = comparison_df['F1-Score'].idxmax()
        best_model = comparison_df.iloc[best_idx]
        
        print(f"\n🏆 Best Performing Model:")
        print(f"   Feature: {best_model['Feature']}")
        print(f"   Model: {best_model['Model']}")
        print(f"   F1-Score: {best_model['F1-Score']:.4f}")
        
        return comparison_df
    
    def analyze_results(self, comparison_df):
        """Provide detailed analysis and insights."""
        print("\n" + "=" * 60)
        print("8. ANALYSIS & INSIGHTS")
        print("=" * 60)
        
        print("\n📊 Key Findings:")
        
        # Feature comparison
        bow_avg = comparison_df[comparison_df['Feature'] == 'BoW']['F1-Score'].mean()
        tfidf_avg = comparison_df[comparison_df['Feature'] == 'TF-IDF']['F1-Score'].mean()
        
        print(f"\n1. Feature Extraction Comparison:")
        if tfidf_avg > bow_avg:
            print(f"   ✓ TF-IDF outperforms BoW (F1: {tfidf_avg:.4f} vs {bow_avg:.4f})")
            print("   → TF-IDF's term weighting identifies more discriminative features")
        else:
            print(f"   ✓ BoW performs comparably to TF-IDF (F1: {bow_avg:.4f} vs {tfidf_avg:.4f})")
        
        # Algorithm comparison
        svm_scores = comparison_df[comparison_df['Model'].str.contains('SVM')]['F1-Score']
        rf_scores = comparison_df[comparison_df['Model'] == 'Random Forest']['F1-Score']
        
        print(f"\n2. Algorithm Comparison:")
        if svm_scores.mean() > rf_scores.mean():
            print(f"   ✓ SVM outperforms Random Forest (F1: {svm_scores.mean():.4f} vs {rf_scores.mean():.4f})")
            print("   → SVM excels with high-dimensional sparse text data")
        else:
            print(f"   ✓ Random Forest competitive with SVM (F1: {rf_scores.mean():.4f} vs {svm_scores.mean():.4f})")
        
        # Kernel comparison
        print(f"\n3. SVM Kernel Analysis:")
        for kernel in ['linear', 'rbf', 'poly']:
            kernel_scores = comparison_df[comparison_df['Model'] == f'SVM ({kernel})']['F1-Score']
            if not kernel_scores.empty:
                print(f"   • {kernel.capitalize()} kernel: F1 = {kernel_scores.mean():.4f}")
        
        print(f"\n💡 Recommendations:")
        best_model = comparison_df.loc[comparison_df['F1-Score'].idxmax()]
        print(f"   • Use {best_model['Model']} with {best_model['Feature']} features")
        print(f"   • Expected performance: {best_model['F1-Score']:.1%} F1-Score")
        
        if 'linear' in best_model['Model'].lower():
            print("   • Linear SVM is computationally efficient for text classification")
        
        return comparison_df
    
    def run_complete_pipeline(self):
        """Execute the complete pipeline."""
        print("TEXT CLASSIFICATION USING SUPPORT VECTOR MACHINES")
        print("=" * 60)
        print("Complete End-to-End Implementation (Fast Version)")
        print("Author: ML Engineer | Date: January 2026")
        print("=" * 60)
        
        # Execute pipeline
        train_data, test_data = self.load_data()
        X_train_text, X_test_text, y_train, y_test, target_names = self.preprocess_data(train_data, test_data)
        features = self.extract_features(X_train_text, X_test_text)
        best_svm_models = self.train_and_tune_svm(features, y_train)
        svm_results = self.evaluate_models(best_svm_models, features, y_test, target_names)
        rf_results = self.train_random_forest(features, y_train, y_test)
        comparison_df = self.create_comparison_table(svm_results, rf_results)
        final_analysis = self.analyze_results(comparison_df)
        
        return {
            'svm_results': svm_results,
            'rf_results': rf_results,
            'comparison': comparison_df,
            'target_names': target_names
        }

def main():
    """Main function to run the project."""
    classifier = TextClassificationSVM()
    results = classifier.run_complete_pipeline()
    
    print("\n" + "=" * 60)
    print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\n✅ Demonstrated:")
    print("   • Comprehensive text preprocessing")
    print("   • Feature extraction (BoW & TF-IDF)")
    print("   • SVM with multiple kernels")
    print("   • Hyperparameter tuning")
    print("   • Model evaluation & comparison")
    print("   • Random Forest comparison")
    print("   • Detailed analysis & insights")
    
    return results

if __name__ == "__main__":
    results = main()