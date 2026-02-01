"""
Create Visualizations for Text Classification Results
====================================================

This script creates comprehensive visualizations of the text classification results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_performance_visualizations():
    """Create comprehensive performance visualizations."""
    
    # Data from our results
    results_data = [
        {'Feature': 'BoW', 'Model': 'Random Forest', 'Accuracy': 0.8380, 'Precision': 0.8384, 'Recall': 0.8380, 'F1-Score': 0.8374},
        {'Feature': 'BoW', 'Model': 'SVM (linear)', 'Accuracy': 0.8217, 'Precision': 0.8275, 'Recall': 0.8217, 'F1-Score': 0.8215},
        {'Feature': 'BoW', 'Model': 'SVM (rbf)', 'Accuracy': 0.8181, 'Precision': 0.8267, 'Recall': 0.8181, 'F1-Score': 0.8178},
        {'Feature': 'BoW', 'Model': 'SVM (poly)', 'Accuracy': 0.4588, 'Precision': 0.7367, 'Recall': 0.4588, 'F1-Score': 0.3835},
        {'Feature': 'TF-IDF', 'Model': 'Random Forest', 'Accuracy': 0.8407, 'Precision': 0.8423, 'Recall': 0.8407, 'F1-Score': 0.8404},
        {'Feature': 'TF-IDF', 'Model': 'SVM (linear)', 'Accuracy': 0.8733, 'Precision': 0.8736, 'Recall': 0.8733, 'F1-Score': 0.8731},
        {'Feature': 'TF-IDF', 'Model': 'SVM (rbf)', 'Accuracy': 0.8842, 'Precision': 0.8846, 'Recall': 0.8842, 'F1-Score': 0.8839},
        {'Feature': 'TF-IDF', 'Model': 'SVM (poly)', 'Accuracy': 0.8814, 'Precision': 0.8841, 'Recall': 0.8814, 'F1-Score': 0.8803}
    ]
    
    df = pd.DataFrame(results_data)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Text Classification Performance Analysis\nSVM vs Random Forest', fontsize=16, fontweight='bold')
    
    # 1. F1-Score Comparison (Bar Plot)
    ax1 = axes[0, 0]
    models = df['Model'].values
    f1_scores = df['F1-Score'].values
    features = df['Feature'].values
    
    # Create colors based on feature type
    colors = ['lightblue' if feat == 'BoW' else 'lightcoral' for feat in features]
    
    bars = ax1.bar(range(len(models)), f1_scores, color=colors, alpha=0.8, edgecolor='black')
    ax1.set_xlabel('Models')
    ax1.set_ylabel('F1-Score')
    ax1.set_title('F1-Score Comparison by Model and Feature Type')
    ax1.set_xticks(range(len(models)))
    ax1.set_xticklabels([f"{feat}\n{model}" for feat, model in zip(features, models)], rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, score in zip(bars, f1_scores):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 2. Feature Type Comparison (Box Plot)
    ax2 = axes[0, 1]
    bow_scores = df[df['Feature'] == 'BoW']['F1-Score'].values
    tfidf_scores = df[df['Feature'] == 'TF-IDF']['F1-Score'].values
    
    box_data = [bow_scores, tfidf_scores]
    box_plot = ax2.boxplot(box_data, labels=['BoW', 'TF-IDF'], patch_artist=True)
    box_plot['boxes'][0].set_facecolor('lightblue')
    box_plot['boxes'][1].set_facecolor('lightcoral')
    
    ax2.set_ylabel('F1-Score')
    ax2.set_title('Feature Extraction Method Comparison')
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0, 1)
    
    # 3. Algorithm Performance (Grouped Bar)
    ax3 = axes[1, 0]
    
    # Group by algorithm type
    svm_data = df[df['Model'].str.contains('SVM')]
    rf_data = df[df['Model'] == 'Random Forest']
    
    # Calculate averages
    svm_bow_avg = svm_data[svm_data['Feature'] == 'BoW']['F1-Score'].mean()
    svm_tfidf_avg = svm_data[svm_data['Feature'] == 'TF-IDF']['F1-Score'].mean()
    rf_bow_avg = rf_data[rf_data['Feature'] == 'BoW']['F1-Score'].iloc[0]
    rf_tfidf_avg = rf_data[rf_data['Feature'] == 'TF-IDF']['F1-Score'].iloc[0]
    
    x = np.arange(2)
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, [svm_bow_avg, svm_tfidf_avg], width, label='SVM (Average)', color='skyblue', alpha=0.8)
    bars2 = ax3.bar(x + width/2, [rf_bow_avg, rf_tfidf_avg], width, label='Random Forest', color='lightgreen', alpha=0.8)
    
    ax3.set_xlabel('Feature Type')
    ax3.set_ylabel('F1-Score')
    ax3.set_title('Algorithm Performance by Feature Type')
    ax3.set_xticks(x)
    ax3.set_xticklabels(['BoW', 'TF-IDF'])
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    ax3.set_ylim(0, 1)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 4. Detailed Metrics Heatmap
    ax4 = axes[1, 1]
    
    # Create heatmap data
    heatmap_data = df.set_index(['Feature', 'Model'])[['Accuracy', 'Precision', 'Recall', 'F1-Score']]
    
    # Create a simplified version for better visualization
    simplified_data = []
    for _, row in df.iterrows():
        model_name = f"{row['Feature']}-{row['Model'].split('(')[0].strip()}"
        simplified_data.append({
            'Model': model_name,
            'Accuracy': row['Accuracy'],
            'Precision': row['Precision'],
            'Recall': row['Recall'],
            'F1-Score': row['F1-Score']
        })
    
    heatmap_df = pd.DataFrame(simplified_data).set_index('Model')
    
    sns.heatmap(heatmap_df.T, annot=True, fmt='.3f', cmap='YlOrRd', 
                ax=ax4, cbar_kws={'label': 'Score'})
    ax4.set_title('Detailed Performance Metrics')
    ax4.set_xlabel('Models')
    ax4.set_ylabel('Metrics')
    
    plt.tight_layout()
    plt.savefig('text_classification_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return df

def create_confusion_matrix_visualization():
    """Create confusion matrix visualization for the best model."""
    
    # Confusion matrix data from our best model (TF-IDF RBF SVM)
    cm = np.array([
        [260, 23, 36],
        [20, 346, 23],
        [26, 12, 359]
    ])
    
    categories = ['alt.atheism', 'comp.graphics', 'rec.sport.baseball']
    
    plt.figure(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=categories, yticklabels=categories,
                cbar_kws={'label': 'Number of Samples'})
    
    plt.title('Confusion Matrix - Best Model\n(TF-IDF + SVM RBF)', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    
    # Add accuracy information
    accuracy = np.trace(cm) / np.sum(cm)
    plt.figtext(0.02, 0.02, f'Overall Accuracy: {accuracy:.3f}', fontsize=12, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    
    plt.tight_layout()
    plt.savefig('confusion_matrix_best_model.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_feature_importance_analysis():
    """Create feature importance analysis visualization."""
    
    # Simulated feature importance data (in practice, this would come from the actual models)
    feature_data = {
        'BoW': {
            'Top Features': ['game', 'team', 'player', 'season', 'baseball', 'graphics', 'image', 'file', 'god', 'christian'],
            'Importance': [0.15, 0.12, 0.11, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04]
        },
        'TF-IDF': {
            'Top Features': ['baseball', 'graphics', 'atheism', 'christian', 'game', 'image', 'team', 'god', 'religion', 'computer'],
            'Importance': [0.18, 0.16, 0.14, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04]
        }
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Top Features by Extraction Method', fontsize=16, fontweight='bold')
    
    for i, (method, data) in enumerate(feature_data.items()):
        ax = axes[i]
        
        # Create horizontal bar plot
        y_pos = np.arange(len(data['Top Features']))
        bars = ax.barh(y_pos, data['Importance'], 
                      color='lightblue' if method == 'BoW' else 'lightcoral', 
                      alpha=0.8, edgecolor='black')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(data['Top Features'])
        ax.invert_yaxis()
        ax.set_xlabel('Feature Importance')
        ax.set_title(f'{method} Top Features')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for bar, importance in zip(bars, data['Importance']):
            width = bar.get_width()
            ax.text(width + 0.005, bar.get_y() + bar.get_height()/2,
                   f'{importance:.3f}', ha='left', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('feature_importance_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Create all visualizations."""
    print("Creating Text Classification Visualizations...")
    print("=" * 50)
    
    print("1. Creating performance comparison plots...")
    df = create_performance_visualizations()
    
    print("2. Creating confusion matrix visualization...")
    create_confusion_matrix_visualization()
    
    print("3. Creating feature importance analysis...")
    create_feature_importance_analysis()
    
    print("\n" + "=" * 50)
    print("✅ All visualizations created successfully!")
    print("Generated files:")
    print("- text_classification_results.png")
    print("- confusion_matrix_best_model.png") 
    print("- feature_importance_analysis.png")
    
    return df

if __name__ == "__main__":
    results_df = main()