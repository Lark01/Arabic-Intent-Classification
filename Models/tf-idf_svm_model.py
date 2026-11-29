import re
from io import BytesIO
from urllib.request import urlopen
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

BASE_URL = "https://huggingface.co/datasets/AmazonScience/massive/resolve/3bd4e0530ac0c00de08b40919a592a1644d57da7/ar-SA/"

def clean_arabic(text):
    text = str(text)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = text.replace("ـ", "")
    return re.sub(r"\s+", " ", text).strip()

def load_data(split):
    url = f"{BASE_URL}{split}-00000-of-00001.parquet"
    with urlopen(url, timeout=60) as response:
        df = pd.read_parquet(BytesIO(response.read()))
    if not {"utt", "intent"}.issubset(df.columns):
        raise ValueError(f"The {split} file does not contain utt and intent columns.")
    df = df.dropna(subset=["utt", "intent"]).copy()
    df["utt"] = df["utt"].map(clean_arabic)
    df["intent"] = df["intent"].astype(str)
    return df[df["utt"] != ""].reset_index(drop=True)

def build_model(c):
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True))
        ])),
        ("classifier", LinearSVC(C=c))
    ])

def main():
    train_df = load_data("train")
    val_df = load_data("validation")
    test_df = load_data("test")
    print(f"Loaded {len(train_df)} training, {len(val_df)} validation and {len(test_df)} test utterances.")
    best_c = None
    best_f1 = -1
    for c in [0.1, 1, 3, 10]:
        model = build_model(c)
        model.fit(train_df["utt"], train_df["intent"])
        predictions = model.predict(val_df["utt"])
        score = f1_score(val_df["intent"], predictions, average="macro", zero_division=0)
        print(f"C={c} | Validation accuracy: {accuracy_score(val_df['intent'], predictions):.4f} | Validation macro F1: {score:.4f}")
        if score > best_f1:
            best_f1 = score
            best_c = c
    final_df = pd.concat([train_df, val_df], ignore_index=True)
    final_model = build_model(best_c)
    final_model.fit(final_df["utt"], final_df["intent"])
    test_predictions = final_model.predict(test_df["utt"])
    print(f"\nSelected C: {best_c}")
    print(f"Test accuracy: {accuracy_score(test_df['intent'], test_predictions):.4f}")
    print(f"Test macro F1: {f1_score(test_df['intent'], test_predictions, average='macro', zero_division=0):.4f}")
    print("\nClassification report:")
    print(classification_report(test_df["intent"], test_predictions, zero_division=0))
    joblib.dump(final_model, "tfidf_svm_model.joblib")
    print("\nSaved model to tfidf_svm_model.joblib")

if __name__ == "__main__":
    main()
