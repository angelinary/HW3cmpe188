# assignment_text_classification.py

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")


# =========================
# 1. Load dataset
# =========================

DATA_PATH = "train_with_task_type.csv"

# Option A: local file
if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)

# Option B: download from GitHub if file is missing
else:
    url = "https://raw.githubusercontent.com/lkk688/CoderGym/main/Nemotron/train_with_task_type.csv"
    df = pd.read_csv(url)
    df.to_csv(DATA_PATH, index=False)

print("Dataset shape:", df.shape)
print(df.head())
print(df.columns)


# =========================
# 2. Choose text column + label
# =========================

TARGET_COL = "task_type"

# Try to automatically find a useful text column
possible_text_cols = [
    "prompt",
    "question",
    "input",
    "text",
    "problem",
    "response",
    "query"
]

TEXT_COL = None
for col in possible_text_cols:
    if col in df.columns:
        TEXT_COL = col
        break

# If no obvious text column is found, combine all non-label text columns
if TEXT_COL is None:
    text_cols = [
        col for col in df.columns
        if col != TARGET_COL and df[col].dtype == "object"
    ]
    df["combined_text"] = df[text_cols].fillna("").agg(" ".join, axis=1)
    TEXT_COL = "combined_text"

print("Using text column:", TEXT_COL)
print("Using target column:", TARGET_COL)


# =========================
# 3. Basic preprocessing
# =========================

df = df[[TEXT_COL, TARGET_COL]].dropna()
df[TEXT_COL] = df[TEXT_COL].astype(str).str.lower().str.strip()
df[TARGET_COL] = df[TARGET_COL].astype(str)

print("\nClass distribution:")
print(df[TARGET_COL].value_counts())


# =========================
# 4. Train-test split
# =========================

X = df[TEXT_COL]
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================
# 5. Define ML pipelines
# =========================

pipelines = {
    "TF-IDF + Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=30000,
            ngram_range=(1, 2),
            stop_words="english"
        )),
        ("clf", MultinomialNB())
    ]),

    "TF-IDF + Linear SVM": Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=30000,
            ngram_range=(1, 2),
            stop_words="english"
        )),
        ("clf", LinearSVC())
    ]),

    "TF-IDF + Random Forest": Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=15000,
            ngram_range=(1, 2),
            stop_words="english"
        )),
        ("clf", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "TF-IDF + KNN": Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words="english"
        )),
        ("clf", KNeighborsClassifier(
            n_neighbors=5
        ))
    ])
}


# =========================
# 6. Train and evaluate
# =========================

results = []
reports = {}

for name, model in pipelines.items():
    print(f"\nTraining: {name}")

    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train

    start_infer = time.time()
    y_pred = model.predict(X_test)
    inference_time = time.time() - start_infer

    accuracy = accuracy_score(y_test, y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "Training Time (s)": train_time,
        "Inference Time (s)": inference_time
    })

    reports[name] = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    print("Accuracy:", accuracy)
    print("F1-Score:", f1)
    print("Training time:", train_time)
    print("Inference time:", inference_time)


results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="F1-Score", ascending=False)

print("\nFinal comparison:")
print(results_df)

results_df.to_csv("model_comparison_results.csv", index=False)


# =========================
# 7. Save classification reports
# =========================

with open("classification_reports.txt", "w", encoding="utf-8") as f:
    for name, report in reports.items():
        f.write("=" * 80 + "\n")
        f.write(name + "\n")
        f.write("=" * 80 + "\n")
        f.write(report + "\n\n")


# =========================
# 8. Visualizations
# =========================

plt.figure(figsize=(10, 6))
plt.bar(results_df["Model"], results_df["Accuracy"])
plt.xticks(rotation=30, ha="right")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.tight_layout()
plt.savefig("accuracy_comparison.png", dpi=300)
plt.close()


plt.figure(figsize=(10, 6))
plt.bar(results_df["Model"], results_df["F1-Score"])
plt.xticks(rotation=30, ha="right")
plt.ylabel("Weighted F1-Score")
plt.title("Model F1-Score Comparison")
plt.tight_layout()
plt.savefig("f1_comparison.png", dpi=300)
plt.close()


plt.figure(figsize=(10, 6))
plt.bar(results_df["Model"], results_df["Training Time (s)"])
plt.xticks(rotation=30, ha="right")
plt.ylabel("Training Time in Seconds")
plt.title("Training Time Comparison")
plt.tight_layout()
plt.savefig("training_time_comparison.png", dpi=300)
plt.close()


plt.figure(figsize=(10, 6))
plt.bar(results_df["Model"], results_df["Inference Time (s)"])
plt.xticks(rotation=30, ha="right")
plt.ylabel("Inference Time in Seconds")
plt.title("Inference Time Comparison")
plt.tight_layout()
plt.savefig("inference_time_comparison.png", dpi=300)
plt.close()


plt.figure(figsize=(8, 6))
plt.scatter(
    results_df["Training Time (s)"],
    results_df["F1-Score"]
)

for i, row in results_df.iterrows():
    plt.annotate(
        row["Model"],
        (row["Training Time (s)"], row["F1-Score"]),
        fontsize=8
    )

plt.xlabel("Training Time in Seconds")
plt.ylabel("Weighted F1-Score")
plt.title("Performance vs Training Speed")
plt.tight_layout()
plt.savefig("performance_vs_training_time.png", dpi=300)
plt.close()


plt.figure(figsize=(8, 6))
plt.scatter(
    results_df["Inference Time (s)"],
    results_df["F1-Score"]
)

for i, row in results_df.iterrows():
    plt.annotate(
        row["Model"],
        (row["Inference Time (s)"], row["F1-Score"]),
        fontsize=8
    )

plt.xlabel("Inference Time in Seconds")
plt.ylabel("Weighted F1-Score")
plt.title("Performance vs Inference Speed")
plt.tight_layout()
plt.savefig("performance_vs_inference_time.png", dpi=300)
plt.close()


print("\nSaved files:")
print("model_comparison_results.csv")
print("classification_reports.txt")
print("accuracy_comparison.png")
print("f1_comparison.png")
print("training_time_comparison.png")
print("inference_time_comparison.png")
print("performance_vs_training_time.png")
print("performance_vs_inference_time.png")