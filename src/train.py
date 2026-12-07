"""Pipeline d'entraînement EmotionText AI. Lancer depuis la racine : python -m src.train"""
import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from config import load_config
from data_loader import load_emotion_dataset, add_emotion_names
from cleaning import prepare_dataframe
from preprocessing import preprocess_data
from models import train_tfidf_model, create_rnn_model, create_lstm_model
from evaluate import calculate_metrics, evaluate_predictions, plot_training_history


def train_recurrent_model(model, model_name, X_train, y_train, X_val, y_val,
            class_weights, epochs=15, batch_size=32, patience=3):
    
    model_path = Path(f"model/{model_name}_best.keras")

    callbacks = [
        ModelCheckpoint(str(model_path), monitor="val_loss", save_best_only=True,mode="min", verbose=1),
        EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, mode="min", verbose=1),
    ]

    start = time.time()

    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
        batch_size=batch_size, class_weight=class_weights, callbacks=callbacks, verbose=1
    )
    return history, time.time() - start, model_path


def main():
    config = load_config()

    labels = config["labels"]
    model_cfg = config["models"]
    prep_cfg = config["preprocessing"]

    train_df, val_df, test_df = load_emotion_dataset(config["dataset"]["name"])

    cleaned = []

    for df in [train_df, val_df, test_df]:
        df = add_emotion_names(df, labels)
        cleaned.append(prepare_dataframe(df))

    train_df, val_df, test_df = cleaned

    for name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        df.to_csv(Path("data/processed") / f"{name}_clean.csv", index=False)

    train_texts = train_df["text_clean"].tolist()
    train_labels = train_df["label"].astype(int).tolist()
    val_texts = val_df["text_clean"].tolist()
    val_labels = val_df["label"].astype(int).tolist()
    test_texts = test_df["text_clean"].tolist()
    test_labels = test_df["label"].astype(int).tolist()

    data = preprocess_data(
        train_texts, train_labels, val_texts, val_labels, test_texts, test_labels,
        max_length=prep_cfg["max_sequence_length"],
        vocabulary_size=prep_cfg["vocabulary_size"], oov_token=prep_cfg["oov_token"],
        padding=prep_cfg["padding"], truncating=prep_cfg["truncating"]
    )

    X_train, X_val = data["X_train"], data["X_validation"]
    y_train = np.asarray(train_labels)
    y_val = np.asarray(val_labels)
    class_weights = data["class_weights"]
    vocab_size = min(prep_cfg["vocabulary_size"], len(data["tokenizer"].word_index) + 1)
    max_length = prep_cfg["max_sequence_length"]

    vectorizer, baseline = train_tfidf_model(train_texts, train_labels, model_cfg["tfidf_max_features"], model_cfg["random_state"])

    baseline_val_pred = baseline.predict(vectorizer.transform(val_texts))
    validation_results = [
        {"model": "TFIDF et logistic regression", **calculate_metrics(y_val, baseline_val_pred)}
                        ]
    
    import joblib
    joblib.dump(vectorizer, Path("models/tfidf_vectorizer_pip.joblib"))
    joblib.dump(baseline, Path("models/tfidf_logistic_regression.joblib"))

    common = dict(vocab_size=vocab_size, max_length=max_length,
                  embedding_dim=model_cfg["embedding_dim"], units=model_cfg["recurrent_units"],
                  learning_rate=model_cfg["learning_rate"])
    
    recurrent_runs = []
    for model_name, builder in [("simple_rnn", create_rnn_model), ("lstm", create_lstm_model)]:
        
        model = builder(**common)

        model.summary()

        history, duration, checkpoint_path = train_recurrent_model(
            model, model_name, X_train, y_train, X_val, y_val, class_weights, model_cfg["epochs"], model_cfg["batch_size"], model_cfg["patience"]
        )

        best_model = tf.keras.models.load_model(checkpoint_path)

        val_pred = np.argmax(best_model.predict(X_val, verbose=0), axis=1)

        validation_results.append({"model": model_name, **calculate_metrics(y_val, val_pred), "training_time_seconds": duration})

        plot_training_history(history, model_name)

        recurrent_runs.append((model_name, best_model, history, duration, checkpoint_path))

    comparison = pd.DataFrame(validation_results).sort_values("F1-score", ascending=False)
    comparison.to_csv(Path("reports/figures/validation_comparison.csv", index=False))

    print("\ncomparaison sur validation :\n", comparison.to_string(index=False))

    best_name = comparison.iloc[0]["model"]

    if best_name == "TF-IDF Logistic Regression":
        test_pred = baseline.predict(vectorizer.transform(test_texts))
        final_result = evaluate_predictions(test_labels, test_pred, "TFIDF_baseline")
        final_model_type = "tfidf"
        joblib.dump(vectorizer, Path("models/selected_vectorizer.joblib"))
        joblib.dump(baseline, Path("models/selected_tfidf_model.joblib"))
    else:
        for run in recurrent_runs:
           if run[0] == best_name.lower():
              selected_model = run[1]
        test_pred = np.argmax(selected_model.predict(data["X_test"], verbose=0), axis=1)
        final_result = evaluate_predictions(test_labels, test_pred, best_name,)
        selected_model.save(Path("models/emotion_model.keras"))
        final_model_type = "keras"

    with open(Path("models/tokenizer.pkl"), "wb") as file:
        pickle.dump(data["tokenizer"], file)

    metadata = {"model_type": final_model_type, "model_name": best_name,
                "max_sequence_length": max_length, "vocabulary_size": vocab_size,
                "labels": labels}
    
    with open(Path("models/metadata.json"), "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
