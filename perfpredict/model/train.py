import pandas as pd
from skops.io import dump
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from perfpredict.utils.model_helpers import (
    generate_labels_vasp,
    get_modelname_vasp,
    generate_labels_qe,
    get_modelname_qe,
)
from perfpredict.utils.parser import parse_args


def train_vasp(args):
    df = pd.read_csv("vasp_training_data.csv")

    feats = [
        "N_at",
        "N_e",
        "N_k",
        "N_g",
        "kpar",
        "nproc",
        # unused now
        #   "is_hybrid", "is_spin_polarized", "has_soc",
        #   "ncore","nsim", "algo", "threads",
    ]
    targets = "loop_time"

    # Generate one model per combination of calculation modes.
    labs = generate_labels_vasp()

    for lab in labs:
        query_cpu = df["is_gpu"] == lab["is_gpu"]
        query_spin = df["is_spin_polarized"] == lab["is_spin_polarized"]
        query_soc = df["has_soc"] == lab["has_soc"]
        #    query_ldau = df["is_ldau"] == lab["is_ldau"]
        query_hybrid = df["is_hybrid"] == lab["is_hybrid"]

        df_part = df[query_cpu & query_hybrid & query_spin & query_soc]
        if df_part.size < 5:
            print("too few samples, skipping model training for:")
            for label in lab:
                print(label, lab[label])
            continue

        X, y = df_part[feats], df_part[targets]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        model = RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=1
        )  # check scaling.

        print("Training model...")
        model.fit(X, y)
        print("Training complete.")

        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print("\n--- Model Evaluation (on Test Set) ---")
        print(f"R-squared (R2): {r2:.4f}")
        print(f"Mean Absolute Error (MAE): {mae:.2f} seconds")

        model_filename = get_modelname_vasp(lab, lab["is_gpu"])
        dump(model, model_filename)
        print(f"\nModel saved to {model_filename}")

        print("\n--- Feature Importance ---")
        importances = model.feature_importances_
        for name, importance in sorted(
            zip(feats, importances, strict=True), key=lambda x: x[1], reverse=True
        ):
            print(f"{name}: {importance:.3f}")


def train_qe(args):
    """Trains Random Forest models for Quantum ESPRESSO."""
    df = pd.read_csv("qe_training_data.csv")

    feats = [
        "N_at",
        "N_e",
        "N_k",
        "N_g",
        "nproc",
        "ecutwfc",
    ]
    targets = "loop_time"

    labs = generate_labels_qe()

    for lab in labs:
        query_cpu = df["is_gpu"] == lab["is_gpu"]
        query_spin = df["is_spin_polarized"] == lab["is_spin_polarized"]
        query_soc = df["has_soc"] == lab["has_soc"]
        query_hybrid = df["is_hybrid"] == lab["is_hybrid"]

        df_part = df[query_cpu & query_hybrid & query_spin & query_soc]
        if df_part.size < 5:
            continue

        X, y = df_part[feats], df_part[targets]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)

        model.fit(X, y)

        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"\nTraining QE model for {lab}: R2={r2:.4f}, MAE={mae:.2f}s")

        model_filename = get_modelname_qe(lab, lab["is_gpu"])
        dump(model, model_filename)
        print(f"Model saved to {model_filename}")


def train():
    args = parse_args()
    if args.app == "vasp":
        train_vasp(args)
    elif args.app == "qe":
        train_qe(args)
