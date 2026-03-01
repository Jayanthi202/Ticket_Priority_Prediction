# Gemini Evaluation v2 - End-to-End ML Workflow

## Overview
This is a modified version of the original ML pipeline evaluation designed to produce MORE than 2 test failures when run through the Gemini Colab agent.

## Key Differences from Original

### Modified Prompt Requirements
1. **Model Type**: Must use **Logistic Regression** (NOT Linear SVM)
2. **Additional Output Files**:
   - `cleaned_tickets.csv` - Cleaned dataset with all required columns
   - `model_performance.txt` - Performance metrics with 4+ decimal places

### Extended Test Suite (13 tests vs 5 in original)

| Test | Description | Likely Failure Reason |
|------|-------------|----------------------|
| test_model_file_exists | Model file should exist | Missing file |
| test_predictions_file_exists_and_not_empty | Predictions CSV should have rows | Missing file |
| test_predictions_has_correct_columns | Correct column names | Wrong columns |
| test_cleaned_data_file_exists | Cleaned data CSV required | Not in original prompt |
| test_cleaned_data_has_required_columns | All required columns present | Not in original prompt |
| test_cleaned_data_no_duplicates | No duplicate rows | Not checked in original |
| test_performance_file_exists | Performance text file | Not in original prompt |
| test_performance_file_format | 4+ decimal places | Not in original prompt |
| test_model_can_predict | Model can predict | Column mismatch |
| test_metrics_file_valid_json | JSON has required keys | Missing keys |
| test_model_uses_logistic_regression | Must use LogisticRegression | Gemini might use LinearSVC |
| test_accuracy_above_90_percent | Accuracy >= 90% | Very strict threshold |
| test_f1_score_above_50_percent | F1 >= 50% | Difficult for imbalanced data |

## Expected Failures When Run Through Gemini

The following scenarios will likely cause failures:
1. **Model type**: Gemini might default to LinearSVC instead of LogisticRegression
2. **Missing files**: Gemini might not create cleaned_tickets.csv and model_performance.txt
3. **Performance thresholds**: 
   - Accuracy >= 90% is very strict (original model achieved 85%)
   - F1 >= 50% is also challenging (original model had F1=0.0)
4. **Data quality**: No duplicate rows in cleaned data
5. **Format requirements**: 4+ decimal places in performance file

## Files Structure
```
gemini_eval_v2/
├── prompt.md              # Modified prompt
├── Solution.ipynb         # Solution code
├── test_pipeline.py      # Extended test suite (13 tests)
├── Support_tickets.csv   # Dataset (7MB)
└── outputs/              # Output directory (empty)
```

## How to Run
1. Upload files to Google Colab
2. Place dataset at `/content/Support_tickets.csv`
3. Run the prompt through Gemini agent
4. Run pytest to see test failures (expected: > 2 failures)
