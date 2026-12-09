import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re                                               # Regular Expression
import nltk                                             # Natural Language Toolki used for Natural Language Processing (NLP).
from nltk.corpus import stopwords                       # stopwords
from nltk.stem import PorterStemmer                     #    Stemming
from sklearn.feature_extraction.text import CountVectorizer #  BoW
from sklearn.feature_extraction.text import TfidfVectorizer # TF-IDF
from sklearn.model_selection import train_test_split    # Split into training and testing data
from sklearn.naive_bayes import MultinomialNB           # Multinomial Naive Bayes classifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC                       # SVM      
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)
from sklearn.model_selection import GridSearchCV
import joblib
from scipy.sparse import save_npz                   # As TF-IDF matrices are sparse. To avoid unnecessarily storing millions of 0 values.


# Download English stop words
nltk.download('stopwords')

# Load stop words
stop_words = set(stopwords.words('english'))


# Load dataset
df = pd.read_csv("data/Reviews.csv")
# pd.set_option('display.max_colwidth', None)

# Display first 5 records
print('------  df.head()----------')
print(df.head())


# Total rows and columns
print("Dataset Shape:", df.shape)

# Dataset information
print('------  df.info()----------')
df.info()

# Statistical summary
print('------  df.describe()----------')
print(df.describe())

# Missing values per column
print("\n Missing Values:")
print(df.isnull().sum())

# Total duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Unique ratings
print("\nUnique Scores:", sorted(df['Score'].dropna().unique()))


'''
Sentiment
Positive    443777          ~84%
Negative     82037          ~16%
'''
# Exclude neutral reviews as they do not contribute to negative or positive sentiment 
df = df[df['Score'] != 3].copy()

# Create sentiment column
df['Sentiment'] = df['Score'].apply(
    lambda x: 'Positive' if x >= 4 else 'Negative'
)

print("\nSentiment Distribution:")
print(df['Sentiment'].value_counts())

print("\nSentiment Percentage:")
print(df['Sentiment'].value_counts(normalize=True) * 100)

print("\nTotal Reviews:", len(df))


# step 1.6
sentiment_counts = df['Sentiment'].value_counts()
plt.figure( figsize=(7, 5) )
sns.countplot(
    data=df,
    x='Sentiment',
    hue='Sentiment',
    order=['Negative', 'Positive'],
    palette='Set2',
    legend=False
)
plt.title('Distribution of Positive and Negative Reviews')
plt.xlabel('Sentiment')
plt.ylabel('Number of Reviews')

plt.tight_layout()
# plt.show()


# step 1.7
# Calculate review length in words
# - Mean = 79 words;  - Median = 55 words
# The mean is considerably higher than the median.
# This suggests that some very lengthy reviews are pulling the average upwards.

# Combine Summary and Text
df['CombinedText'] = (
    df['Summary'].fillna('').str.strip()
    + ' '
    + df['Text'].fillna('').str.strip()
)

# Remove extra spaces
df['CombinedText'] = df['CombinedText'].str.replace(
    r'\s+', ' ', regex=True
).str.strip()

# Calculate review length using combined text
df['ReviewLength'] = df['CombinedText'].apply(
    lambda x: len(x.split())
)

# Display statistical summary
print("\nReview Length Statistics:")
print(df['ReviewLength'].describe())


# Visualize Review Length Distribution  
# Observation - 
# The histogram is strongly right-skewed (positively skewed).
# Most reviews are relatively short; As the number of words increases, the number of reviews decreases.
# A small number of reviews are exceptionally long.

plt.figure(figsize=(10, 5))
sns.histplot(
    data=df,
    x='ReviewLength',
    bins=50,
    kde=True
)

plt.title('Distribution of Amazon Review Lengths')
plt.xlabel('Number of Words')
plt.ylabel('Number of Reviews')

plt.tight_layout()
# plt.show()

#####  Preprocessing  START

# Download English stop words
nltk.download('stopwords')
# Load stop words
stop_words = set(stopwords.words('english'))
# Words important for sentiment analysis
negation_words = {
    'not', 'no', 'nor', 'never', 'neither',
    'nobody', 'nothing', 'nowhere',
    'hardly', 'scarcely', 'barely', 'without',
    'cannot'
}
# Exclude these words from stop-word removal
stop_words = stop_words - negation_words

# Convert CombinedText to lowercase
df['CleanedText'] = df['CombinedText'].str.lower()

# Expand negative contractions
contractions = {
    "can't": "cannot",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "won't": "will not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "couldn't": "could not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not"
}
for contraction, replacement in contractions.items():
    df['CleanedText'] = df['CleanedText'].str.replace(
        rf"\b{re.escape(contraction)}\b",
        replacement,
        regex=True
    )

# complete URLs, HTML tags, Punctuation and special characters generally don't contribute much to our basic word-based 
#       feature extraction techniques (BoW and TF-IDF).

# Remove complete URLs
df['CleanedText'] = df['CleanedText'].str.replace(
    r'https?://\S+|www\.\S+',
    ' ',
    regex=True
)
# Remove HTML tags such as <br>, <br />, <p>, etc.
df['CleanedText'] = df['CleanedText'].str.replace(
    r'<[^>]+>',
    ' ',
    regex=True
)
# Remove punctuation and special characters
df['CleanedText'] = df['CleanedText'].str.replace(
    r'[^a-z0-9\s]',
    ' ',
    regex=True
)
# Remove extra spaces
df['CleanedText'] = df['CleanedText'].str.replace(
    r'\s+',
    ' ',
    regex=True
).str.strip()
#  Removed punctuation and special characters
print('\n Removed punctuation and special characters -----------')
print(df[['Text', 'CombinedText', 'CleanedText']].head())

# Tokenization and Remove stop words
df['CleanedText'] = df['CleanedText'].apply(
    lambda text: ' '.join(
        word for word in text.split()
        if word not in stop_words
    )
)


###  Implemented Tokenization and Remove stop words
print('\n Implemented safe stop-word removal -----------')
print(df[['Text', 'CombinedText', 'CleanedText']].head())


### Using NLTK Porter Stemmer 
# Stemming reduces words to their root or base-like form by removing common word endings.
stemmer = PorterStemmer()  

# Stemming
df['CleanedText'] = df['CleanedText'].apply(
    lambda text: ' '.join(
        stemmer.stem(word) for word in text.split()
    )
)
###  Implemented Stemming 
print('\n Implemented Stemming -----------')
print(df[['Text', 'CombinedText', 'CleanedText']].head())
#####  Preprocessing  END

#### Feature Extraction START
''' Bag of Words:
1. Creating a vocabulary of unique words from all reviews.
2. Counting how frequently each word appears in each review.
3. Representing each review as a numerical vector of word counts.

CountVectorizer is a Scikit-learn class that implements the Bag of Words technique.
It performs two major operations:
1. Identifies unique words across the reviews and creates a vocabulary.
2. Counts how many times each vocabulary word appears in each review.
'''
# Initialize Bag of Words
bow_vectorizer = CountVectorizer()

# Convert cleaned reviews into numerical representation
bow_matrix = bow_vectorizer.fit_transform(df['CleanedText'])

# Display matrix dimensions
print("BoW Matrix Shape:", bow_matrix.shape)

# Display vocabulary size
print("Vocabulary Size:", len(bow_vectorizer.vocabulary_))

# Display first 5 reviews as a DataFrame
bow_df = pd.DataFrame(
    bow_matrix[:5].toarray(),
    columns=bow_vectorizer.get_feature_names_out()
)

print("Total Reviews:", bow_matrix.shape[0])
print("Total Features:", bow_matrix.shape[1])

print("\nFirst 30 vocabulary terms:")
print(bow_vectorizer.get_feature_names_out()[:30])

print(df['CleanedText'].head(10).to_string())

###  Implemented BoW 
print('\n Implemented BoW -----------')
print(bow_df.head())

# Initialize TF-IDF Vectorizer
tfidf_vectorizer = TfidfVectorizer()

# Convert cleaned reviews into TF-IDF numerical representation
tfidf_matrix = tfidf_vectorizer.fit_transform(df['CleanedText'])

# Display matrix dimensions
print("TF-IDF Matrix Shape:", tfidf_matrix.shape)

# Display vocabulary size
print("Vocabulary Size:", len(tfidf_vectorizer.vocabulary_))

# Display total reviews and features
print("Total Reviews:", tfidf_matrix.shape[0])
print("Total Features:", tfidf_matrix.shape[1])

# Convert first 5 reviews into a DataFrame for inspection
tfidf_df = pd.DataFrame(
    tfidf_matrix[:5].toarray(),
    columns=tfidf_vectorizer.get_feature_names_out()
)
print(tfidf_df.head())

# Display non-zero BoW features for the first review
print("BoW - First Review:")
print(bow_df.iloc[0][bow_df.iloc[0] > 0])

# Display non-zero TF-IDF features for the first review
print("\nTF-IDF - First Review:")
print(tfidf_df.iloc[0][tfidf_df.iloc[0] > 0])


#### Feature Extraction END 



# Step 4 Model Building Separate features and target START

# Separate features and target
X = df['CleanedText']
y = df['Sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y        # It maintains this same ratio in both training and testing datasets.
)

# Check the dimensions
print("\n Training and testing data: ")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)


### Learn vocabulary and transform training data BoW
X_train_bow = bow_vectorizer.fit_transform(X_train)

# Transform testing data using the same vocabulary
X_test_bow = bow_vectorizer.transform(X_test)

# Bow Display dimensions
print("\n Bow dimensions: ")
print("BoW Training Matrix:", X_train_bow.shape) # (420651, 74151)   the vocabulary was learned from X_train only. 
print("BoW Testing Matrix:", X_test_bow.shape)   #  (105163, 74151)  The same vocabulary is used to transform X_test

### Learn vocabulary and calculate TF-IDF weights from training data
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

# Transform testing data using the same vocabulary and IDF weights
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# Display dimensions
print("\n TF-IDF dimensions: ")
print("TF-IDF Training Matrix:", X_train_tfidf.shape)
print("TF-IDF Testing Matrix:", X_test_tfidf.shape)


# Create folder to store reusable artifacts
os.makedirs("artifacts", exist_ok=True)

# Save TF-IDF sparse matrices
save_npz("artifacts/X_train_tfidf.npz", X_train_tfidf)
save_npz("artifacts/X_test_tfidf.npz", X_test_tfidf)

# Save training and testing labels
np.save("artifacts/y_train.npy", y_train.to_numpy())
np.save("artifacts/y_test.npy", y_test.to_numpy())

# Save fitted TF-IDF vectorizer for future predictions
joblib.dump(tfidf_vectorizer, "artifacts/tfidf_vectorizer.pkl")

print("TF-IDF matrices, labels and vectorizer saved successfully.")

## Multinomial Naive Bayes using BoW features.
mnb_bow = MultinomialNB()

# print default params 
print("\nDefault params:")
print(mnb_bow.get_params())

# Train MNB using BoW features
mnb_bow.fit(X_train_bow, y_train)

# Predict sentiment for test reviews
y_pred_mnb_bow = mnb_bow.predict(X_test_bow)

print("\nMNB BoW Actual Labels:")
print(y_test.head(10).values)
print("\nMNB BoW Predicted Labels:")
print(y_pred_mnb_bow[:10])

# Initialize MNB classifier for TF-IDF
mnb_tfidf = MultinomialNB()

# Train the classifier MNB
mnb_tfidf.fit(X_train_tfidf, y_train)

# Predict on test data
y_pred_mnb_tfidf = mnb_tfidf.predict(X_test_tfidf)

print("\nMNB TF-IDF Actual Labels:")
print(y_test.head(10).values)
print("\nMNB TF-IDF Predicted Labels:")
print(y_pred_mnb_tfidf[:10])


### Initialize Logistic Regression classifier
lr_bow = LogisticRegression(max_iter=1000)

# Train Logistic Regression using BoW features
lr_bow.fit(X_train_bow, y_train)

# Predict sentiment for test reviews
y_pred_lr_bow = lr_bow.predict(X_test_bow)

print("LR BoW Actual Labels:")
print(y_test.head(10).values)

print("\nLR BoW Predicted Labels:")
print(y_pred_lr_bow[:10])


### Initialize Logistic Regression classifier for TF-IDF
lr_tfidf = LogisticRegression(max_iter=1000)

# Train Logistic Regression using TF-IDF features
lr_tfidf.fit(X_train_tfidf, y_train)

# Predict sentiment for test reviews
y_pred_lr_tfidf = lr_tfidf.predict(X_test_tfidf)

print("LR TF-IDF Actual Labels:")
print(y_test.head(10).values)
print("\nLR TF-IDF Predicted Labels:")
print(y_pred_lr_tfidf[:10])

### Initialize SVM classifier for BoW
svm_bow = LinearSVC()

# Train
svm_bow.fit(X_train_bow, y_train)

# Predict
y_pred_svm_bow = svm_bow.predict(X_test_bow)

print("\nSVM BoW Actual Labels:")
print(y_test.head(10).values)
print("\nSVM BoW Predicted Labels:")
print(y_pred_svm_bow[:10])

# Initialize SVM classifier for TF-IDF
svm_tfidf = LinearSVC()

# Train SVM using TF-IDF features
svm_tfidf.fit(X_train_tfidf, y_train)

# Predict sentiment for test reviews
y_pred_svm_tfidf = svm_tfidf.predict(X_test_tfidf)

print("\nSVM TF-IDF Actual Labels:")
print(y_test.head(10).values)
print("\nSVM TF-IDF Predicted Labels:")
print(y_pred_svm_tfidf[:10])
# Step 4 Model Building Separate features and target END

''' 
# Step 5 Model Evaluation START
models = {
    'MNB - BoW': y_pred_mnb_bow,
    'MNB - TF-IDF': y_pred_mnb_tfidf,
    'LR - BoW': y_pred_lr_bow,
    'LR - TF-IDF': y_pred_lr_tfidf,
    'SVM - BoW': y_pred_svm_bow,
    'SVM - TF-IDF': y_pred_svm_tfidf
}

for model_name, predictions in models.items():

    print(f"\n{'=' * 50}")
    print(f"Model: {model_name}")
    print('=' * 50)

    print(classification_report(
        y_test,
        predictions,
        labels=['Negative', 'Positive'],
        zero_division=0
    ))

for model_name, predictions in models.items():
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=['Negative', 'Positive']
    )
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Negative', 'Positive'],
        yticklabels=['Negative', 'Positive']
    )
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted Label')
    plt.ylabel('Actual Label')

    plt.show()
# Step 5 Model Evaluation END    



comparison = []
for model_name, predictions in models.items():
    # Metrics for Negative class
    neg_precision, neg_recall, neg_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=['Negative'],
            average='macro',
            zero_division=0
        )
    )
    # Metrics for Positive class
    pos_precision, pos_recall, pos_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=['Positive'],
            average='macro',
            zero_division=0
        )
    )
    # Overall metrics
    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average='macro',
            zero_division=0
        )
    )
    comparison.append({
        'Model': model_name,
        'Accuracy': accuracy_score(y_test, predictions),
        'Negative Precision': neg_precision,
        'Negative Recall': neg_recall,
        'Negative F1': neg_f1,
        'Positive F1': pos_f1,
        'Macro Precision': macro_precision,
        'Macro Recall': macro_recall,
        'Macro F1': macro_f1
    })
comparison_df = pd.DataFrame(comparison)
print(comparison_df.round(4).to_string(index=False))


# Store detailed reports and confusion matrices
detailed_reports = []
confusion_records = []

for model_name, predictions in models.items():

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        labels=['Negative', 'Positive'],
        output_dict=True,
        zero_division=0
    )

    for sentiment in ['Negative', 'Positive']:
        detailed_reports.append({
            'Model': model_name,
            'Sentiment': sentiment,
            'Precision': report[sentiment]['precision'],
            'Recall': report[sentiment]['recall'],
            'F1-score': report[sentiment]['f1-score'],
            'Support': report[sentiment]['support']
        })

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=['Negative', 'Positive']
    ).ravel()

    confusion_records.append({
        'Model': model_name,
        'TN': tn,
        'FP': fp,
        'FN': fn,
        'TP': tp
    })


# Convert records into DataFrames
detailed_df = pd.DataFrame(detailed_reports)
confusion_df = pd.DataFrame(confusion_records)


# Export all sheets into one Excel workbook
with pd.ExcelWriter(
    'sentiment_model_evaluation.xlsx',
    engine='openpyxl'
) as writer:

    comparison_df.to_excel(
        writer, sheet_name='Model Comparison', index=False
    )

    detailed_df.to_excel(
        writer, sheet_name='Detailed Reports', index=False
    )

    confusion_df.to_excel(
        writer, sheet_name='Confusion Matrices', index=False
    )

print("Evaluation records exported successfully!")
'''


# ============================================================
# STEP 5: MODEL EVALUATION, COMPARISON AND EXCEL REPORTING
# ============================================================


# ------------------------------------------------------------
# 1. Define all trained models
# ------------------------------------------------------------

models = {
    'MNB - BoW': y_pred_mnb_bow,
    'MNB - TF-IDF': y_pred_mnb_tfidf,
    'LR - BoW': y_pred_lr_bow,
    'LR - TF-IDF': y_pred_lr_tfidf,
    'SVM - BoW': y_pred_svm_bow,
    'SVM - TF-IDF': y_pred_svm_tfidf
}


# ------------------------------------------------------------
# 2. Initialize report collections
# ------------------------------------------------------------

comparison = []
detailed_reports = []
confusion_records = []


# ------------------------------------------------------------
# 3. Evaluate each model
# ------------------------------------------------------------

for model_name, predictions in models.items():

    print(f"\n{'=' * 60}")
    print(f"MODEL: {model_name}")
    print('=' * 60)

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        labels=['Negative', 'Positive'],
        output_dict=True,
        zero_division=0
    )

    # Display classification report
    print(classification_report(
        y_test,
        predictions,
        labels=['Negative', 'Positive'],
        zero_division=0
    ))

    # --------------------------------------------------------
    # 3A. Store detailed class-wise metrics
    # --------------------------------------------------------

    for sentiment in ['Negative', 'Positive']:

        detailed_reports.append({
            'Model': model_name,
            'Sentiment': sentiment,
            'Precision': report[sentiment]['precision'],
            'Recall': report[sentiment]['recall'],
            'F1-score': report[sentiment]['f1-score'],
            'Support': report[sentiment]['support']
        })

    # --------------------------------------------------------
    # 3B. Calculate comparison metrics
    # --------------------------------------------------------

    neg_precision, neg_recall, neg_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=['Negative'],
            average='macro',
            zero_division=0
        )
    )

    pos_precision, pos_recall, pos_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=['Positive'],
            average='macro',
            zero_division=0
        )
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average='macro',
            zero_division=0
        )
    )

    comparison.append({
        'Model': model_name,
        'Accuracy': accuracy_score(y_test, predictions),

        'Negative Precision': neg_precision,
        'Negative Recall': neg_recall,
        'Negative F1': neg_f1,

        'Positive Precision': pos_precision,
        'Positive Recall': pos_recall,
        'Positive F1': pos_f1,

        'Macro Precision': macro_precision,
        'Macro Recall': macro_recall,
        'Macro F1': macro_f1
    })

    # --------------------------------------------------------
    # 3C. Generate confusion matrix and heatmap
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=['Negative', 'Positive']
    )

    tn, fp, fn, tp = cm.ravel()

    confusion_records.append({
        'Model': model_name,
        'TN': tn,
        'FP': fp,
        'FN': fn,
        'TP': tp
    })

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Negative', 'Positive'],
        yticklabels=['Negative', 'Positive']
    )

    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted Label')
    plt.ylabel('Actual Label')
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# 4. Convert collected records into DataFrames
# ------------------------------------------------------------

comparison_df = pd.DataFrame(comparison)
detailed_df = pd.DataFrame(detailed_reports)
confusion_df = pd.DataFrame(confusion_records)


# ------------------------------------------------------------
# 5. Display model comparison
# ------------------------------------------------------------

print("\nMODEL PERFORMANCE COMPARISON")
print(comparison_df.round(4).to_string(index=False))


# ------------------------------------------------------------
# 6. Export all evaluation results to Excel
# ------------------------------------------------------------

output_file = 'sentiment_model_evaluation.xlsx'

with pd.ExcelWriter(
    output_file,
    engine='openpyxl'
) as writer:

    comparison_df.to_excel(
        writer,
        sheet_name='Model Comparison',
        index=False
    )

    detailed_df.to_excel(
        writer,
        sheet_name='Detailed Reports',
        index=False
    )

    confusion_df.to_excel(
        writer,
        sheet_name='Confusion Matrices',
        index=False
    )


print(f"\nEvaluation records exported successfully:: {output_file}")


# ============================================================
# STEP 5 COMPLETED
# ============================================================


