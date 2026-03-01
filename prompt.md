# End-to-End LLM Evaluation Prompt: Customer Support Ticket Priority Classification

You are an expert machine learning engineer tasked with building a complete, reproducible, end-to-end machine learning workflow to classify support tickets into **high priority (1)** and **low priority (0)**. The dataset is provided as a CSV file at:

`/content/Support_tickets.csv`

You must not modify the original dataset. The goal is to implement a production-ready pipeline that performs data loading, cleaning, feature engineering, model training, evaluation, artifact generation, and test execution in a single Colab environment.

## Objective

Build a supervised learning system that predicts ticket priority using both **text features** from ticket descriptions and **structured metadata**. The final model should achieve strong performance on a held-out test set and produce reproducible artifacts for audit and evaluation.

## Dataset Handling & Validation

After loading the CSV into a pandas DataFrame named `df`, normalize column names to lowercase with underscores. The dataset may contain different column naming conventions. You must robustly map and create the following logical fields if missing:

- `ticket_id`  
- `created_at`  
- `category`  
- `channel`  
- `num_previous_tickets`  
- `sentiment_score`  
- `resolution_time_hours`  
- `priority`  
- `description`  

Do not drop rows due to missing values. Instead, clean and impute invalid or missing values appropriately.

## Data Cleaning & Feature Engineering

Perform the following steps:

1. Remove duplicate rows.  
2. Clean `category` and `channel` by trimming whitespace and converting to lowercase.  
3. Parse `created_at` into datetime, handling mixed formats and invalid values.  
4. Extract temporal features: `day_of_week`, `hour_of_day`, and `month`.  
5. Convert `num_previous_tickets` to numeric and fill missing values with 0.  
6. Clean `sentiment_score` and `resolution_time_hours` by stripping non-numeric characters and converting to float.  
7. Create the binary target `is_high_priority` using the mapping:  
   {high, high-priority, urgent, 1, p1, critical} → 1, else 0.  

Use the following final features:

- Text: `description`  
- Categorical: `category`, `channel`  
- Numeric: `num_previous_tickets`, `sentiment_score`, `resolution_time_hours`, `day_of_week`, `hour_of_day`, `month`

## Modeling & Evaluation

Split the dataset using stratified sampling with `test_size = 0.2` and `random_state = 42`. Build a preprocessing pipeline using `ColumnTransformer` with:

- TF-IDF vectorization (unigrams + bigrams) for text  
- One-hot encoding for categorical features  
- Passthrough for numeric features  

Train a **Logistic Regression** classifier (NOT Linear SVM) with class balancing. Evaluate performance using **Accuracy** and **F1-score** on the test set. Store the following variables:

- `best_model_name`  
- `best_f1_score`  

## Outputs & Artifacts

Save the following files to `/content/`:

1. `ticket_priority_model.joblib` – trained model  
2. `ticket_priority_predictions.csv` – predictions with columns:  
   `ticket_id`, `true_label`, `predicted_label`  
3. `preprocessing_stats.json` – summary of preprocessing steps and metrics  
4. `feature_importance.png` – visualization or placeholder performance figure  
5. **NEW**: `cleaned_tickets.csv` – cleaned dataset with columns: `ticket_id`, `description`, `category`, `channel`, `num_previous_tickets`, `sentiment_score`, `resolution_time_hours`, `day_of_week`, `hour_of_day`, `month`, `is_high_priority`  
6. **NEW**: `model_performance.txt` – text file containing accuracy and F1-score with at least 4 decimal places

## Testing & Verification

Execute unit tests using `pytest` within the Colab environment. At least one test must intentionally fail to demonstrate LLM evaluation behavior. Capture and provide console output as evidence of test execution.

Do not ask for clarification. Execute the entire workflow end-to-end and produce all required artifacts with the exact filenames and formats specified.
