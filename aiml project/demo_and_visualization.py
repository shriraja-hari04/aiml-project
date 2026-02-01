"""
Demonstration and Visualization Script for Text Classification SVM Project
=========================================================================

This script provides additional visualizations and demonstrations of the 
text classification system, including performance plots and feature analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from text_classification_svm import TextClassificationSVM
import pandas as pd
from sklearn.metrics import confusion_matrix
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

def create_performance_visualizations(results):
    """
    Create comprehensive visualizations of model performance.
    
    Args:
        results (dict): Results from the text classification pipeline
    """
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Text Classification Performance Analysis', fontsize=16, fontweight='bold')
    
    # Extract data for plotting
    comparison_df = results['comparison']
    
    # 1. Model Performance Comparison (Bar Plot)
    ax1 = axes[0, 0]
    models = comparison_df['Model'].values
    f1_scores = comparison_df['F1-Score'].values
    features = comparison_df['Feature'].values
    
    # Create grouped bar plot
    x_pos = np.arange(len(models))
    colors = ['skyblue' if 'BoW' in feat else 'lightcoral' for feat in features]
    
    bars = ax1.bar(x_pos, f1_scores, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Models')
    ax1.set_ylabel('F1-Score')
    ax1.set_title('Model Performance Comparison')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, score in zip(bars, f1_scores):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{score:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 2. Feature Type Comparison (Box Plot)
    ax2 = axes[0, 1]
    bow_scores = comparison_df[comparison_df['Feature'] == 'BoW']['F1-Score'].values
    tfidf_scores = comparison_df[comparison_df['Feature'] == 'TF-IDF']['F1-Score'].values
    
    box_data = [bow_scores, tfidf_scores]
    box_plot = ax2.boxplot(box_data, labels=['BoW', 'TF-IDF'], patch_artist=True)
    box_plot['boxes'][0].set_facecolor('skyblue')
    box_plot['boxes'][1].set_facecolor('lightcoral')
    
    ax2.set_ylabel('F1-Score')
    ax2.set_title('Feature Extraction Method Comparison')
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Algorithm Type Comparison (Pie Chart)
    ax3 = axes[1, 0]
    svm_avg = comparison_df[comparison_df['Model'].str.contains('SVM')]['F1-Score'].mean()
    rf_avg = comparison_df[comparison_df['Model'] == 'Random Forest']['F1-Score'].mean()
    
    algorithm_scores = [svm_avg, rf_avg]
    algorithm_labels = ['SVM (Average)', 'Random Forest']
    colors_pie = ['lightblue', 'lightgreen']
    
    wedges, texts, autotexts = ax3.pie(algorithm_scores, labels=algorithm_labels, 
                                      colors=colors_pie, autopct='%1.3f',
                                      startangle=90)
    ax3.set_title('Average Performance by Algorithm Type')
    
    # 4. Detailed Metrics Heatmap
    ax4 = axes[1, 1]
    metrics_data = comparison_df[['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score']].set_index('Model')
    
    sns.heatmap(metrics_data.T, annot=True, fmt='.3f', cmap='YlOrRd', 
                ax=ax4, cbar_kws={'label': 'Score'})
    ax4.set_title('Detailed Performance Metrics Heatmap')
    ax4.set_xlabel('Models')
    ax4.set_ylabel('Metrics')
    
    plt.tight_layout()
    plt.savefig('model_performance_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_confusion_matrix_visualization(results):
    """
    Create confusion matrix visualizations for the best performing models.
    
    Args:
        results (dict): Results from the text classification pipeline
    """
    # Find best model
    comparison_df = results['comparison']
    best_model_idx = comparison_df['F1-Score'].idxmax()
    best_model_info = comparison_df.iloc[best_model_idx]
    
    print(f"Creating confusion matrix for best model: {best_model_info['Model']} with {best_model_info['Feature']} features")
    
    # This is a placeholder - in a real implementation, you would need to store
    # the actual predictions and true labels to create the confusion matrix
    print("Note: Confusion matrix visualization would require storing predictions during evaluation.")
    print("This is implemented in the main classification script's evaluate_models method.")

def analyze_feature_importance(results):
    """
    Analyze and visualize feature importance from the models.
    
    Args:
        results (dict): Results from the text classification pipeline
    """
    print("\nFeature Analysis:")
    print("=" * 50)
    
    features = results['features']
    
    for feature_type, feature_data in features.items():
        print(f"\n{feature_data['name']} Features:")
        vectorizer = feature_data['vectorizer']
        feature_names = vectorizer.get_feature_names_out()
        
        print(f"Total features: {len(feature_names)}")
        print(f"Sample features: {', '.join(feature_names[:10])}")
        
        # Show vocabulary statistics
        if hasattr(vectorizer, 'vocabulary_'):
            vocab_size = len(vectorizer.vocabulary_)
            print(f"Vocabulary size: {vocab_size}")

def create_learning_curve_analysis():
    """
    Demonstrate how to create learning curves for the models.
    """
    print("\nLearning Curve Analysis:")
    print("=" * 50)
    print("Learning curves help understand how model performance changes with training data size.")
    print("This analysis would show:")
    print("- Training and validation scores vs. training set size")
    print("- Whether the model benefits from more training data")
    print("- Signs of overfitting or underfitting")
    print("\nTo implement learning curves, use sklearn.model_selection.learning_curve")

def main():
    """
    Run the demonstration and visualization script.
    """
    print("TEXT CLASSIFICATION SVM - DEMONSTRATION & VISUALIZATION")
    print("=" * 60)
    
    # Run the main classification pipeline
    classifier = TextClassificationSVM()
    results = classifier.run_complete_pipeline()
    
    # Create visualizations
    print("\nCreating performance visualizations...")
    create_performance_visualizations(results)
    
    # Analyze features
    analyze_feature_importance(results)
    
    # Create confusion matrix visualization
    create_confusion_matrix_visualization(results)
    
    # Learning curve analysis
    create_learning_curve_analysis()
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETED!")
    print("=" * 60)
    print("\nGenerated files:")
    print("- model_performance_analysis.png: Comprehensive performance visualizations")
    print("- Console output: Detailed analysis and insights")

if __name__ == "__main__":
    main()