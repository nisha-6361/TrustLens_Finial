
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from config import (
    DATASET_ROOT,
    MODEL_PATH,
    METRICS_PATH,
    INVENTORY_PATH
)

from trustlens.dataset import scan_dataset
from trustlens.features import extract_from_file, FEATURE_NAMES


def main():

    print("\n========== TRUSTLENS TRAINING ==========\n")

    # 1. Scan dataset
    print("Scanning dataset...")

    df = scan_dataset()

    if df.empty:
        raise SystemExit("No audio files found.")

    df.to_csv(INVENTORY_PATH, index=False)

    print("\nDataset inventory:")
    print(df["Label"].value_counts().to_string())

    # 2. Keep only recognized labels
    labeled = df[df["Label"].isin(["REAL", "FAKE"])]

    real = labeled[labeled["Label"] == "REAL"]
    fake = labeled[labeled["Label"] == "FAKE"]

    if len(real) < 10 or len(fake) < 10:
        raise SystemExit(
            "\nNot enough labeled files.\n"
            "Check reports/dataset_inventory.csv.\n"
            "Both REAL and FAKE need at least 10 readable files."
        )

    # 3. Balanced random sampling
    max_per_class = 500

    real = real.sample(
        n=min(max_per_class, len(real)),
        random_state=42
    )

    fake = fake.sample(
        n=min(max_per_class, len(fake)),
        random_state=42
    )

    selected = pd.concat([real, fake]).sample(
        frac=1,
        random_state=42
    )

    # 4. Extract features
     
    # 4. Extract features
    X = []
    y = []
    skipped = []

    print("\nExtracting audio features...")

    for index, row in enumerate(selected.itertuples(), start=1):

        try:
            features = extract_from_file(row.Path)

            if len(features) != len(FEATURE_NAMES):
                raise ValueError(
                    f"Feature count mismatch: "
                    f"{len(features)} instead of {len(FEATURE_NAMES)}"
                )

            X.append(features)
            y.append(row.Label)

            print(f"SUCCESS: {row.Path}")

        except Exception as error:

            skipped.append({
                "file": row.Path,
                "error": str(error)
            })

            print(f"\nFAILED: {row.Path}")
            print(f"REASON: {error}")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    print("\n========== DATASET SUMMARY ==========")
    print("Successfully processed:", len(X))
    print("Skipped files:", len(skipped))
    print("REAL samples:", np.sum(y == "REAL"))
    print("FAKE samples:", np.sum(y == "FAKE"))

    if skipped:
        pd.DataFrame(skipped).to_csv(
            "skipped_files.csv",
            index=False
        )

    if len(X) < 20 or len(set(y)) < 2:
        raise SystemExit(
            "\nNot enough usable audio files. "
            "Check the FAILED messages above."
        )


    # 5. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # 6. Build machine-learning pipeline
    model = Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", RandomForestClassifier(
            n_estimators=250,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    # 7. Train
    print("\nTraining model...")

    model.fit(X_train, y_train)

    # 8. Predict test data
    predictions = model.predict(X_test)

    print("\nActual test labels:")
    print(pd.Series(y_test).value_counts())

    print("\nPredicted test labels:")
    print(pd.Series(predictions).value_counts())

    print("\nActual vs Predicted:")
    print(pd.crosstab(
      pd.Series(y_test, name="Actual"),
      pd.Series(predictions, name="Predicted")
    ))


    # 9. Evaluate
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label="FAKE",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="FAKE",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="FAKE",
        zero_division=0
    )

    cm = confusion_matrix(
    y_test,
    predictions,
    labels=["FAKE", "REAL"]
    )

    report = classification_report(
    y_test,
    predictions,
    labels=["FAKE", "REAL"],
    target_names=["FAKE", "REAL"],
    zero_division=0
    )

    # 10. Save model
    bundle = {
        "pipeline": model,
        "feature_names": FEATURE_NAMES,
        "classes": list(model.classes_)
    }

    joblib.dump(bundle, MODEL_PATH)

    # 11. Save metrics
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "samples_used": int(len(X)),
        "skipped_files": int(len(skipped))
    }

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    if skipped:
        pd.DataFrame(skipped).to_csv(
            METRICS_PATH.parent / "skipped_files.csv",
            index=False
        )

    print("\n========== TRAINING COMPLETE ==========")

    print(f"Accuracy:  {accuracy:.8%}")
    print(f"Precision: {precision:.5%}")
    print(f"Recall:    {recall:.6%}")
    print(f"F1 Score:  {f1:.7%}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)

    print("\nSaved model:", MODEL_PATH)
    print("Saved metrics:", METRICS_PATH)

    print(
        "\nIMPORTANT: These metrics come from a random split. "
        "They do not establish speaker-independent or real-world accuracy."
    )


if __name__ == "__main__":
    main()
