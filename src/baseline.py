# src/baseline.py
import argparse, json, os, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, RocCurveDisplay)
import joblib


def set_seeds(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_splits(data_dir: Path, use_small: bool, text_col: str):
    suffix = "_small" if use_small else ""
    train = pd.read_csv(data_dir / f"train{suffix}.csv")
    val   = pd.read_csv(data_dir / f"val{suffix}.csv")
    test  = pd.read_csv(data_dir / f"test{suffix}.csv")

    # Normaliza tipos
    for df in (train, val, test):
        if text_col not in df.columns:
            raise ValueError(f"La columna '{text_col}' no existe en {df.columns.tolist()}")
        df[text_col] = df[text_col].astype(str)
        df["label"]  = df["label"].astype(int)

    # Entrenamos con train + val (igual para notebook)
    X_train = pd.concat([train[text_col], val[text_col]], ignore_index=True)
    y_train = pd.concat([train["label"],   val["label"]],   ignore_index=True)
    X_test  = test[text_col]
    y_test  = test["label"]
    return X_train, y_train, X_test, y_test


def build_pipeline(min_df: int, max_df: float, ngram_range, C: float):
    n1, n2 = ngram_range
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(n1, n2),
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=C,
            solver="lbfgs"   # n_jobs no aplica; paraleliza internamente
        ))
    ])
    return pipe


def main():
    parser = argparse.ArgumentParser(description="Baseline TF-IDF + Logistic Regression (misoginia español)")
    parser.add_argument("--data", type=str, default="data", help="Carpeta con train/val/test (.csv)")
    parser.add_argument("--art",  type=str, default="artifacts/baseline_es", help="Carpeta de salida")
    parser.add_argument("--reports", type=str, default="reports", help="Carpeta de reportes (PNG/TXT/JSON)")
    parser.add_argument("--small", action="store_true", help="Usar train_small/val_small/test_small")
    parser.add_argument("--text-col", type=str, default="text", help="Columna de texto a usar (p.ej. text o text_clean)")
    parser.add_argument("--min_df", type=int, default=3, help="min_df del TF-IDF")
    parser.add_argument("--max_df", type=float, default=0.9, help="max_df del TF-IDF")
    parser.add_argument("--ngrams", type=str, default="1,2", help="ngram_range como '1,2' o '1,1'")
    parser.add_argument("--C", type=float, default=1.0, help="C de LogisticRegression")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para reproducibilidad básica")
    args = parser.parse_args()

    set_seeds(args.seed)

    DATA = Path(args.data)
    ART  = Path(args.art);     ART.mkdir(parents=True, exist_ok=True)
    REPO = Path(args.reports); REPO.mkdir(parents=True, exist_ok=True)

    n1, n2 = map(int, args.ngrams.split(","))

    # 1) Cargar datos (train+val para entrenar; test para evaluar)
    X_train, y_train, X_test, y_test = load_splits(DATA, args.small, args.text_col)

    # 2) Pipeline
    pipe = build_pipeline(args.min_df, args.max_df, (n1, n2), args.C)

    # 3) Entrenar
    pipe.fit(X_train, y_train)

    # 4) Evaluar
    y_pred = pipe.predict(X_test)
    f1m = f1_score(y_test, y_pred, average="macro", zero_division=0)
    rep_text = classification_report(y_test, y_pred, zero_division=0)

    print(f"F1-macro (baseline): {f1m:.4f}")
    print(rep_text)

    # 5) Guardar artefactos (pipeline único)
    joblib.dump(pipe, ART / "tfidf_lr.joblib")

    rep_json = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    with open(REPO / "baseline_report.json", "w", encoding="utf-8") as f:
        json.dump(rep_json, f, indent=2, ensure_ascii=False)
    with open(REPO / "baseline_report.txt", "w", encoding="utf-8") as f:
        f.write(rep_text)

    # 6) Matriz de confusión (PNG)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["No misógino", "Misógino"])
    fig, ax = plt.subplots(figsize=(4,4), dpi=150)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Baseline TF-IDF + LR")
    fig.tight_layout()
    fig.savefig(REPO / "baseline_confusion.png")
    plt.close(fig)

    # 7) Curva ROC si hay predict_proba
    try:
        RocCurveDisplay.from_estimator(pipe, X_test, y_test)
        plt.title("Curva ROC — Baseline")
        plt.tight_layout()
        plt.savefig(REPO / "baseline_roc.png", dpi=150)
        plt.close()
    except Exception:
        pass

    # 8) Guardar hiperparámetros usados
    with open(ART / "params.json", "w", encoding="utf-8") as f:
        json.dump({
            "small": args.small,
            "text_col": args.text_col,
            "min_df": args.min_df,
            "max_df": args.max_df,
            "ngrams": [n1, n2],
            "C": args.C,
            "seed": args.seed
        }, f, indent=2, ensure_ascii=False)

    print(f"✅ Pipeline guardado en: {ART/'tfidf_lr.joblib'}")
    print(f"✅ Reportes guardados en: {REPO}")


if __name__ == "__main__":
    main()
