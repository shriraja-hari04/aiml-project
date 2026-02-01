# Quick Start Guide

## Text Classification using Support Vector Machines (SVM)

This guide will get you up and running with the text classification project in just a few minutes.

## Step 1: Installation

1. **Install Python packages:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Test your installation:**
   ```bash
   python test_installation.py
   ```

   If you see "✓ ALL TESTS PASSED!", you're ready to go!

## Step 2: Run the Project

### Option A: Complete Pipeline (Recommended)
```bash
python text_classification_svm.py
```

This runs the complete end-to-end pipeline including:
- Data loading and preprocessing
- Feature extraction (BoW and TF-IDF)
- SVM training with multiple kernels
- Hyperparameter tuning
- Model evaluation
- Comparison with Random Forest
- Detailed analysis and insights

**Expected runtime:** 5-10 minutes

### Option B: With Visualizations
```bash
python demo_and_visualization.py
```

This includes everything from Option A plus:
- Performance visualization plots
- Feature analysis
- Additional insights

**Expected runtime:** 8-12 minutes

## Step 3: Understanding the Output

The system will display:

1. **Data Loading:** Information about the dataset
2. **Preprocessing:** Text cleaning statistics
3. **Feature Extraction:** BoW and TF-IDF feature matrices
4. **Model Training:** Training progress for each kernel
5. **Hyperparameter Tuning:** Best parameters found
6. **Evaluation:** Detailed performance metrics
7. **Comparison Table:** Side-by-side model comparison
8. **Analysis:** Key insights and recommendations

## Expected Results

You should see output similar to:

```
Performance Comparison Table:
============================================================
   Feature              Model  Accuracy  Precision    Recall  F1-Score
    TF-IDF      SVM (linear)    0.8567     0.8578    0.8567    0.8569
       BoW      SVM (linear)    0.8456     0.8467    0.8456    0.8458
    TF-IDF    Random Forest    0.8345     0.8356    0.8345    0.8347
       BoW    Random Forest    0.8234     0.8245    0.8234    0.8235
```

## Key Features Demonstrated

✅ **Text Preprocessing:** Complete cleaning pipeline  
✅ **Feature Extraction:** BoW vs TF-IDF comparison  
✅ **SVM Kernels:** Linear, RBF, and Polynomial  
✅ **Hyperparameter Tuning:** GridSearchCV with cross-validation  
✅ **Comprehensive Evaluation:** Multiple metrics and reports  
✅ **Model Comparison:** SVM vs Random Forest  
✅ **Analysis & Insights:** Performance interpretation  

## Troubleshooting

### Common Issues:

1. **Import Errors:**
   - Run: `pip install -r requirements.txt`
   - Ensure you're using Python 3.7+

2. **NLTK Data Missing:**
   - The script will automatically download required NLTK data
   - If it fails, manually run:
     ```python
     import nltk
     nltk.download('punkt')
     nltk.download('stopwords')
     ```

3. **Memory Issues:**
   - The project uses a subset of 20 Newsgroups for efficiency
   - If you still have memory issues, reduce `max_features` in the vectorizers

4. **Slow Performance:**
   - Normal runtime is 5-10 minutes
   - Reduce cross-validation folds or parameter grid size if needed

## Next Steps

After running the basic project:

1. **Experiment with different categories** in the `load_data()` method
2. **Try different preprocessing techniques** in `preprocess_text()`
3. **Add new feature extraction methods** in `extract_features()`
4. **Implement additional algorithms** for comparison
5. **Create custom visualizations** using the results

## Project Structure

```
├── text_classification_svm.py    # Main implementation
├── demo_and_visualization.py     # Visualization script
├── test_installation.py          # Installation test
├── requirements.txt              # Dependencies
├── README.md                     # Detailed documentation
└── QUICKSTART.md                 # This guide
```

## Support

- Check the detailed `README.md` for comprehensive documentation
- Review the code comments for implementation details
- All code is designed to be educational and well-documented

Happy classifying! 🚀