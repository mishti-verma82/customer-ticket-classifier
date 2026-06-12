import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("Loading dataset...")

df = pd.read_csv("support_tickets.csv")
df = df[["Body", "Department", "Priority"]]
df.dropna(inplace=True)

X = df["Body"].astype(str)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=25000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_vec = vectorizer.fit_transform(X)

#  DEPARTMENT MODEL 
X_train, X_test, y_train, y_test = train_test_split(
    X_vec,
    df["Department"],
    test_size=0.2,
    random_state=42
)

department_model = LogisticRegression(
    max_iter=3000,
    C=3,
    class_weight="balanced"
)

department_model.fit(X_train, y_train)

dept_pred = department_model.predict(X_test)
dept_acc = accuracy_score(y_test, dept_pred)

print(f"Department Accuracy: {dept_acc:.4f}")

#  PRIORITY MODEL 
X_train, X_test, y_train, y_test = train_test_split(
    X_vec,
    df["Priority"],
    test_size=0.2,
    random_state=42
)

priority_model = LogisticRegression(
    max_iter=3000,
    C=3,
    class_weight="balanced"
)

priority_model.fit(X_train, y_train)

priority_pred = priority_model.predict(X_test)
priority_acc = accuracy_score(y_test, priority_pred)

print(f"Priority Accuracy: {priority_acc:.4f}")

#  SAVE MODELS 
joblib.dump(department_model, "department_model.pkl")
joblib.dump(priority_model, "priority_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

joblib.dump({
    "department_accuracy": round(dept_acc * 100, 2),
    "priority_accuracy": round(priority_acc * 100, 2)
}, "metrics.pkl")

print("Models saved successfully.")