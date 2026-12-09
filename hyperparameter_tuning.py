import numpy as np
import joblib
from scipy.sparse import load_npz
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, f1_score


# Load TF-IDF feature matrices
X_train_tfidf = load_npz("artifacts/X_train_tfidf.npz")
X_test_tfidf = load_npz("artifacts/X_test_tfidf.npz")

# Load sentiment labels
y_train = np.load("artifacts/y_train.npy", allow_pickle=True)
y_test = np.load("artifacts/y_test.npy", allow_pickle=True)

# Load fitted TF-IDF vectorizer
tfidf_vectorizer = joblib.load("artifacts/tfidf_vectorizer.pkl")

# Verify loaded artifacts
print("Training features:", X_train_tfidf.shape)
print("Testing features:", X_test_tfidf.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)
print("Vectorizer vocabulary:", len(tfidf_vectorizer.vocabulary_))

print("\nAll artifacts loaded successfully.")





# Initialize Linear SVM
svm = LinearSVC()

# Parameters to evaluate
param_grid = {
    'C': [0.1, 1.0],
    'class_weight': [None, 'balanced']
}

# Optimize F1-score for the Negative class
negative_f1_scorer = make_scorer(
    f1_score,
    pos_label='Negative'
)

# Configure GridSearchCV
grid_search = GridSearchCV(
    estimator=svm,
    param_grid=param_grid,
    scoring=negative_f1_scorer,
    cv=3,
    n_jobs=1,
    verbose=2
)

print("GridSearchCV configuration completed.")


# Start hyperparameter tuning
print("\nStarting Linear SVM hyperparameter tuning...")

grid_search.fit(X_train_tfidf, y_train)

# Display the best parameters and cross-validation score
print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation Negative F1-score:")
print(grid_search.best_score_)



from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import joblib

# Get the best model selected by GridSearchCV
best_svm_model = grid_search.best_estimator_

# Predict sentiment on the test dataset
y_pred_tuned = best_svm_model.predict(X_test_tfidf)

# Evaluate tuned model
print("\nTuned Linear SVM - TF-IDF Evaluation")

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred_tuned))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_tuned))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    y_pred_tuned,
    labels=['Negative', 'Positive']
))

# Save the tuned model
joblib.dump(
    best_svm_model,
    "artifacts/best_svm_tfidf_model.pkl"
)

print("\nTuned model saved successfully.")

