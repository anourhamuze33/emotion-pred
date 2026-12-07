import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from sklearn.utils.class_weight import compute_class_weight


def create_tokenizer(train_texts, vocabulary_size=10000, oov_token="<UNK>"):
    tokenizer = Tokenizer(num_words=vocabulary_size, oov_token=oov_token)
    tokenizer.fit_on_texts(train_texts)
    return tokenizer


def texts_to_sequences(tokenizer, texts):
    return tokenizer.texts_to_sequences(texts)


def apply_padding(sequences, max_length=41, padding="post", truncating="post"):
    return pad_sequences(
        sequences, maxlen=max_length, padding=padding,
        truncating=truncating, value=0
    )


def encode_labels(labels, num_classes=6):
    return to_categorical(np.asarray(labels), num_classes=num_classes)


def calculate_class_weights(labels):
    labels = np.asarray(labels)
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return {int(class_id): float(weight) for class_id, weight in zip(classes, weights)}


def preprocess_data(
    train_texts, train_labels, validation_texts=None, validation_labels=None,
    test_texts=None, test_labels=None, max_length=41, vocabulary_size=10000,
    oov_token="<UNK>", padding="post", truncating="post"
):
    tokenizer = create_tokenizer(train_texts, vocabulary_size, oov_token)
    result = {
        "tokenizer": tokenizer,
        "X_train": apply_padding(texts_to_sequences(tokenizer, train_texts), max_length, padding, truncating),
        "y_train": encode_labels(train_labels),
        "X_validation": None, "y_validation": None,
        "X_test": None, "y_test": None,
        "class_weights": calculate_class_weights(train_labels),
    }
    if validation_texts is not None:
        result["X_validation"] = apply_padding(
            texts_to_sequences(tokenizer, validation_texts), max_length, padding, truncating
        )
    if validation_labels is not None:
        result["y_validation"] = encode_labels(validation_labels)
    if test_texts is not None:
        result["X_test"] = apply_padding(
            texts_to_sequences(tokenizer, test_texts), max_length, padding, truncating
        )
    if test_labels is not None:
        result["y_test"] = encode_labels(test_labels)
    return result


def show_preprocessing_steps(text, tokenizer, max_length=41):
    print("message original :\n", text)
    print("\ntokens :\n", text.lower().split())
    sequence = tokenizer.texts_to_sequences([text])[0]
    print("\nsequence numerique :\n", sequence)
    padded = apply_padding([sequence], max_length=max_length)[0]
    print("\nsequence apres padding :\n", padded)
    return padded
