"""
Installation Test Script for Text Classification SVM Project
============================================================

This script tests if all required packages are installed correctly
and provides a quick functionality check.
"""

def test_imports():
    """Test if all required packages can be imported."""
    print("Testing package imports...")
    
    try:
        import numpy as np
        print("✓ NumPy imported successfully")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print("✓ Pandas imported successfully")
    except ImportError as e:
        print(f"✗ Pandas import failed: {e}")
        return False
    
    try:
        import sklearn
        from sklearn.datasets import fetch_20newsgroups
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
        from sklearn.svm import SVC
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split, GridSearchCV
        from sklearn.metrics import accuracy_score, classification_report
        print("✓ Scikit-learn imported successfully")
    except ImportError as e:
        print(f"✗ Scikit-learn import failed: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✓ Matplotlib imported successfully")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        return False
    
    try:
        import seaborn as sns
        print("✓ Seaborn imported successfully")
    except ImportError as e:
        print(f"✗ Seaborn import failed: {e}")
        return False
    
    try:
        import nltk
        print("✓ NLTK imported successfully")
    except ImportError as e:
        print(f"✗ NLTK import failed: {e}")
        return False
    
    return True

def test_nltk_data():
    """Test if required NLTK data is available."""
    print("\nTesting NLTK data...")
    
    import nltk
    
    try:
        nltk.data.find('tokenizers/punkt')
        print("✓ NLTK punkt tokenizer available")
    except LookupError:
        print("! NLTK punkt tokenizer not found, downloading...")
        try:
            nltk.download('punkt')
            print("✓ NLTK punkt tokenizer downloaded successfully")
        except Exception as e:
            print(f"✗ Failed to download punkt tokenizer: {e}")
            return False
    
    try:
        nltk.data.find('corpora/stopwords')
        print("✓ NLTK stopwords available")
    except LookupError:
        print("! NLTK stopwords not found, downloading...")
        try:
            nltk.download('stopwords')
            print("✓ NLTK stopwords downloaded successfully")
        except Exception as e:
            print(f"✗ Failed to download stopwords: {e}")
            return False
    
    return True

def test_basic_functionality():
    """Test basic functionality of the text classification system."""
    print("\nTesting basic functionality...")
    
    try:
        from sklearn.datasets import fetch_20newsgroups
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import SVC
        from sklearn.metrics import accuracy_score
        
        # Load a small subset of data
        print("Loading test data...")
        categories = ['alt.atheism', 'comp.graphics']
        train_data = fetch_20newsgroups(
            subset='train',
            categories=categories,
            shuffle=True,
            random_state=42,
            remove=('headers', 'footers', 'quotes')
        )
        
        # Take only first 100 samples for quick test
        X_train = train_data.data[:100]
        y_train = train_data.target[:100]
        
        print(f"✓ Loaded {len(X_train)} training samples")
        
        # Test feature extraction
        print("Testing feature extraction...")
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        X_train_tfidf = vectorizer.fit_transform(X_train)
        print(f"✓ Feature extraction successful, shape: {X_train_tfidf.shape}")
        
        # Test SVM training
        print("Testing SVM training...")
        svm_model = SVC(kernel='linear', random_state=42)
        svm_model.fit(X_train_tfidf, y_train)
        print("✓ SVM training successful")
        
        # Test prediction
        print("Testing prediction...")
        train_pred = svm_model.predict(X_train_tfidf)
        train_accuracy = accuracy_score(y_train, train_pred)
        print(f"✓ Prediction successful, training accuracy: {train_accuracy:.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        return False

def main():
    """Run all installation tests."""
    print("TEXT CLASSIFICATION SVM - INSTALLATION TEST")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        print("\n✗ Import tests failed. Please install missing packages using:")
        print("pip install -r requirements.txt")
        return False
    
    # Test NLTK data
    if not test_nltk_data():
        print("\n✗ NLTK data test failed.")
        return False
    
    # Test basic functionality
    if not test_basic_functionality():
        print("\n✗ Basic functionality test failed.")
        return False
    
    print("\n" + "=" * 50)
    print("✓ ALL TESTS PASSED!")
    print("=" * 50)
    print("\nYour installation is ready. You can now run:")
    print("python text_classification_svm.py")
    print("\nOr for visualizations:")
    print("python demo_and_visualization.py")
    
    return True

if __name__ == "__main__":
    main()