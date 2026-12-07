import json
import joblib
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from config import load_config
from cleaning import clean_text
from preprocessing import create_tokenizer


def load_pred_elements():
    metadata_path = Path("models/pred_data.json")
    with (metadata_path).open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    vectorizer = joblib.load("models/tfidf_vectorizer.joblib")
    model = tf.keras.models.load_model("models/lstm_best.keras")
    return metadata, vectorizer, model



def predict_text(text):
    config = load_config()

    metadata, vectorizer, model = load_pred_elements()
    tokenizer = create_tokenizer(text, config["preprocessing"]["vocabulary_size"], )
    cleaned = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    X = pad_sequences(sequence, maxlen=metadata["max_sequence_length"], padding="post", truncating="post", value=0)

    probabilities = model.predict(X)[0]

    predicted_id = np.argmax(probabilities)
    labels = config["labels"]
    print(probabilities)
    print(predicted_id)
    print(labels[predicted_id])
    
    return {
        "emotion": labels[predicted_id],
    }


if __name__ == "__main__":
    examples = ["I am extremely happy about this wonderful news!"]
    for example in examples:
            print("\ntext:", example)
            print(predict_text(example))
