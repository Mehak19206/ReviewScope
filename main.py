
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load the Amazon Fine Food Reviews dataset
data_path = os.path.join("data", "Reviews.csv")

print("Loading Amazon Fine Food Reviews dataset...")

df = pd.read_csv(
    data_path,
    usecols=["Score", "Summary", "Text"]
)

print("\n========== DATASET OVERVIEW ==========")
print(f"Total reviews: {len(df):,}")
print(f"Total columns: {len(df.columns)}")

print("\n========== COLUMN INFORMATION ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== RATING DISTRIBUTION ==========")
print(df["Score"].value_counts().sort_index())

print("\n========== SAMPLE REVIEWS ==========")
print(df[["Score", "Summary", "Text"]].head(5).to_string())

# Remove neutral reviews (3-star ratings)
df = df[df["Score"] != 3].copy()

# Create binary sentiment labels
df["Sentiment"] = df["Score"].apply(
    lambda score: 1 if score >= 4 else 0
)

print("\n========== SENTIMENT DISTRIBUTION ==========")
print(df["Sentiment"].value_counts().rename({
    0: "Negative",
    1: "Positive"
}))

# Combine review summary and review text
df["Review"] = (
    df["Summary"].fillna("") + " " +
    df["Text"].fillna("")
)

# Remove empty reviews
df["Review"] = df["Review"].str.strip()
df = df[df["Review"] != ""].copy()

print("\n========== PREPARED REVIEW DATA ==========")
print(f"Total usable reviews: {len(df):,}")
print(df[["Review", "Sentiment"]].head(3).to_string(index=False))

from sklearn.model_selection import train_test_split

# Use a stratified sample for efficient model training
sample_df = df.sample(
    n=100000,
    random_state=4
)

X = sample_df["Review"]
y = sample_df["Sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN-TEST SPLIT ==========")
print(f"Training reviews: {len(X_train):,}")
print(f"Testing reviews: {len(X_test):,}")

# Convert review text into TF-IDF features
tfidf = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("\n========== TF-IDF VECTORIZATION ==========")
print(f"Training matrix shape: {X_train_tfidf.shape}")
print(f"Testing matrix shape: {X_test_tfidf.shape}")

# Train Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

print("\nTraining sentiment analysis model...")
model.fit(X_train_tfidf, y_train)

print("\nModel training completed successfully!")

# Visualize sentiment distribution
sentiment_counts = df["Sentiment"].map({
    0: "Negative",
    1: "Positive"
}).value_counts()

plt.figure(figsize=(7, 5))
sns.barplot(
    x=sentiment_counts.index,
    y=sentiment_counts.values
)

plt.title("Distribution of Amazon Review Sentiments")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig("outputs/sentiment_distribution.png", dpi=300)
plt.close()

print("\nSentiment distribution chart saved successfully!")

# Generate predictions
y_pred = model.predict(X_test_tfidf)

# Evaluate model performance
print("\n========== MODEL EVALUATION ==========")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"]
))

print("\n========== CONFUSION MATRIX ==========")
print(confusion_matrix(y_test, y_pred))

# Generate confusion matrix heatmap
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.title("ReviewScope - Sentiment Classification")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png", dpi=300)
plt.close()

print("\nConfusion matrix heatmap saved successfully!")

# Analyze incorrectly classified reviews
results = pd.DataFrame({
    "Review": X_test.values,
    "Actual": y_test.values,
    "Predicted": y_pred
})

errors = results[results["Actual"] != results["Predicted"]]

# Export misclassified reviews for further analysis
errors.to_csv(
    "outputs/misclassified_reviews.csv",
    index=False
)

print("\nMisclassified reviews exported successfully!")

print("\n========== ERROR ANALYSIS ==========")
print(f"Total misclassified reviews: {len(errors)}")

print("\nSample misclassified reviews:")
for _, row in errors.head(10).iterrows():
    print("\nReview:", row["Review"][:300])
    print("Actual sentiment:", "Positive" if row["Actual"] == 1 else "Negative")
    print("Predicted sentiment:", "Positive" if row["Predicted"] == 1 else "Negative")
    print("-" * 60)

    # Save trained model and TF-IDF vectorizer
os.makedirs("outputs", exist_ok=True)

joblib.dump(model, "outputs/sentiment_model.pkl")
joblib.dump(tfidf, "outputs/tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")

# Interactive sentiment prediction
print("\n========== AMAZON REVIEW SENTIMENT PREDICTOR ==========")

user_review = input("\nEnter an Amazon product review: ")

if user_review.strip():
    review_vector = tfidf.transform([user_review])
    prediction = model.predict(review_vector)[0]
    probabilities = model.predict_proba(review_vector)[0]

    sentiment = "Positive" if prediction == 1 else "Negative"
    confidence = probabilities[prediction] * 100

    print("\n========== PREDICTION RESULT ==========")
    print(f"Predicted Sentiment: {sentiment}")
    print(f"Model Confidence: {confidence:.2f}%")
else:
    print("Please enter a valid review.")