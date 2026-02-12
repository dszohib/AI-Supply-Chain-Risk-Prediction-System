import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier

from config import DATA_PATH, MODEL_PATH, SCALER_PATH, OUTPUT_PATH
from preprocess import preprocess_data


def train_delay_prediction_model():
    print("📌 Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    print("📌 Preprocessing dataset...")
    df = preprocess_data(df)

    X = df.drop("delay_risk", axis=1)
    y = df["delay_risk"]

    print("📌 Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("📌 Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("📌 Training model...")
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_scaled, y_train)

    print("📌 Evaluating model...")
    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("✅ Model Accuracy:", accuracy)
    print(report)

    print("📌 Saving model + scaler...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    with open(OUTPUT_PATH, "w") as f:
        f.write("MODEL PERFORMANCE REPORT\n")
        f.write("=========================\n\n")
        f.write(f"Accuracy: {accuracy}\n\n")
        f.write(report)

    print("✅ Model saved successfully!")
    print("📌 Report saved to outputs/model_report.txt")


if __name__ == "__main__":
    train_delay_prediction_model()
