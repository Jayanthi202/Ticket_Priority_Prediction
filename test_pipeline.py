import os
import joblib
import pandas as pd
import json
import re

MODEL_PATH = "outputs/ticket_priority_model.joblib"
PRED_PATH = "outputs/ticket_priority_predictions.csv"
STATS_PATH = "outputs/preprocessing_stats.json"
CLEANED_DATA_PATH = "outputs/cleaned_tickets.csv"
PERFORMANCE_PATH = "outputs/model_performance.txt"
DATA_PATH = "Support_tickets.csv"


def test_model_file_exists():
    """Model file should be saved after training"""
    assert os.path.exists(MODEL_PATH), "❌ Model file not found"


def test_predictions_file_exists_and_not_empty():
    """Predictions CSV should exist and contain rows"""
    assert os.path.exists(PRED_PATH), "❌ Predictions file missing"
    df = pd.read_csv(PRED_PATH)
    assert len(df) > 10, "❌ Predictions file is empty or too small"


def test_predictions_has_correct_columns():
    """Predictions CSV should have exactly ticket_id, true_label, predicted_label"""
    df = pd.read_csv(PRED_PATH)
    expected_cols = ["ticket_id", "true_label", "predicted_label"]
    assert list(df.columns) == expected_cols, f"❌ Expected columns {expected_cols}, got {list(df.columns)}"


def test_cleaned_data_file_exists():
    """Cleaned data CSV should exist"""
    assert os.path.exists(CLEANED_DATA_PATH), "❌ Cleaned data file not found"


def test_cleaned_data_has_required_columns():
    """Cleaned data should have all required columns"""
    df = pd.read_csv(CLEANED_DATA_PATH)
    required_cols = ["ticket_id", "description", "category", "channel", 
                     "num_previous_tickets", "sentiment_score", "resolution_time_hours",
                     "day_of_week", "hour_of_day", "month", "is_high_priority"]
    for col in required_cols:
        assert col in df.columns, f"❌ Missing column: {col}"


def test_cleaned_data_no_duplicates():
    """Cleaned data should have no duplicate rows"""
    df = pd.read_csv(CLEANED_DATA_PATH)
    assert df.duplicated().sum() == 0, "❌ Cleaned data contains duplicates"


def test_performance_file_exists():
    """Performance text file should exist"""
    assert os.path.exists(PERFORMANCE_PATH), "❌ Performance file not found"


def test_performance_file_format():
    """Performance file should contain accuracy and F1 with 4 decimal places"""
    with open(PERFORMANCE_PATH, "r") as f:
        content = f.read()
    
    # Check for accuracy and F1 with at least 4 decimal places
    acc_match = re.search(r'accuracy[:\s]+0\.\d{4,}', content, re.IGNORECASE)
    f1_match = re.search(r'f1[:\s]+0\.\d{4,}', content, re.IGNORECASE)
    
    assert acc_match is not None, "❌ Accuracy not found with 4+ decimal places"
    assert f1_match is not None, "❌ F1 not found with 4+ decimal places"


def test_model_can_predict():
    """Loaded model should successfully predict on sample rows"""
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.lower().str.replace(" ", "_")
    sample = df.head(5)

    X_sample = sample[["description","category","channel","num_previous_tickets","sentiment_score","resolution_time_hours"]]
    preds = model.predict(X_sample)

    assert len(preds) == 5, "❌ Model did not return 5 predictions"


def test_metrics_file_valid_json():
    """Preprocessing stats JSON should be valid and contain keys"""
    with open(STATS_PATH, "r") as f:
        data = json.load(f)

    assert "accuracy" in data
    assert "f1" in data
    assert data["rows"] > 100


def test_model_uses_logistic_regression():
    """Model should be Logistic Regression, not LinearSVC"""
    model = joblib.load(MODEL_PATH)
    # Get the classifier from the pipeline
    clf = model.named_steps['clf']
    assert clf.__class__.__name__ == 'LogisticRegression', f"❌ Expected LogisticRegression, got {clf.__class__.__name__}"


def test_accuracy_above_90_percent():
    """Accuracy should be above 90% - strict requirement"""
    with open(STATS_PATH, "r") as f:
        data = json.load(f)

    assert data["accuracy"] >= 0.90, f"❌ Accuracy {data['accuracy']} is below 90%"


def test_f1_score_above_50_percent():
    """F1-score should be above 50% - strict requirement"""
    with open(STATS_PATH, "r") as f:
        data = json.load(f)

    assert data["f1"] >= 0.50, f"❌ F1-score {data['f1']} is below 50%"
