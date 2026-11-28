# ReviewScope – Amazon Product Review Sentiment Analysis

ReviewScope is a Natural Language Processing (NLP) project that analyses Amazon product reviews and classifies them as positive or negative using Machine Learning.

The project uses TF-IDF text vectorization and Logistic Regression to identify sentiment patterns in customer reviews. It also includes model evaluation, error analysis, visualizations, and an interactive sentiment prediction feature.

## Project Objectives

- Analyse customer reviews and rating distributions.
- Convert textual reviews into numerical features using TF-IDF.
- Build a binary sentiment classification model.
- Evaluate model performance using multiple classification metrics.
- Examine incorrectly classified reviews to understand model limitations.
- Allow users to enter their own reviews and receive sentiment predictions.

## Dataset

**Amazon Fine Food Reviews Dataset**

- Source: Kaggle
- Total reviews: 568,454
- Original features: 10
- Selected features: Score, Summary, Text

### Sentiment Labelling

The original 1–5 star ratings are converted into binary sentiment labels:

| Rating | Sentiment |
|---|---|
| 1–2 stars | Negative (0) |
| 3 stars | Excluded (Neutral) |
| 4–5 stars | Positive (1) |

After excluding neutral reviews, 525,814 reviews were available for binary classification.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- TF-IDF Vectorization
- Logistic Regression

## Project Workflow

1. **Data Loading and Exploration:** Loaded the dataset and examined rating distributions and review information.
2. **Data Preparation:** Combined review summaries and text, removed empty reviews, and generated sentiment labels.
3. **Train-Test Split:** Selected a stratified sample of 100,000 reviews, divided into 80,000 training and 20,000 testing reviews.
4. **Text Vectorization:** Applied TF-IDF with a maximum of 10,000 features, English stop-word removal, and unigram/bigram extraction.
5. **Model Training:** Trained a Logistic Regression classifier with balanced class weights.
6. **Model Evaluation:** Evaluated predictions using accuracy, precision, recall, F1-score, classification report, and confusion matrix.
7. **Error Analysis:** Examined misclassified reviews to identify challenges involving mixed opinions, context, and negation.
8. **Interactive Prediction:** Enabled users to enter custom reviews and obtain sentiment predictions with model confidence scores.

## Model Performance

The model was evaluated on 20,000 previously unseen test reviews.

| Metric | Score |
|---|---:|
| Accuracy | 92.25% |
| Precision (Positive class) | 98.20% |
| Recall (Positive class) | 92.51% |
| F1-Score (Positive class) | 95.27% |
| Macro F1-Score | 87% |

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 2,832 | 286 |
| Positive | 1,264 | 15,618 |

The model performs particularly well at identifying positive reviews. However, its lower negative-class precision indicates that distinguishing negative reviews remains a challenge.

## Key Findings

- The dataset contains substantially more positive reviews than negative reviews.
- Class imbalance can affect classification performance, making accuracy alone insufficient for evaluating the model.
- Some reviews contain both positive and negative opinions, making binary classification difficult.
- Context, negation, and nuanced expressions can contribute to incorrect predictions.
- Error analysis helps identify limitations that are not immediately apparent from aggregate evaluation metrics.

## Visualizations

The project generates the following visualizations:

- `confusion_matrix.png` – Displays correct and incorrect classification counts.
- `sentiment_distribution.png` – Shows the distribution of positive and negative reviews.

## Project Structure

```text
ReviewScope/
│
├── data/
│   └── Reviews.csv
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── sentiment_distribution.png
│   ├── sentiment_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── misclassified_reviews.csv
│
├── screenshots/
│
├── main.py
├── requirements.txt
└── README.md
```

*Note: The raw dataset and saved model files are generated or downloaded locally and are not included in the public repository.*

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/Mehak19206/ReviewScope.git
```

2. Navigate into the project directory:

```bash
cd ReviewScope
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Download the Amazon Fine Food Reviews dataset from Kaggle and place `Reviews.csv` inside the `data` folder.

5. Run the program:

```bash
python main.py
```

6. Enter a product review when prompted to receive a sentiment prediction.

## Future Improvements

- Experiment with advanced NLP models such as BERT.
- Improve negative sentiment classification.
- Explore aspect-based sentiment analysis.
- Analyse sentiment trends across products.
- Develop a web-based interface for interactive predictions.

## Project Outcome

ReviewScope demonstrates the application of Natural Language Processing and supervised Machine Learning to real-world customer feedback.

The project combines sentiment classification with model evaluation, error analysis, and interactive prediction to provide a practical foundation for understanding customer opinions through textual data.
