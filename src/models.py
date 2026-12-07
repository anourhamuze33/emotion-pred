from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Embedding, SimpleRNN, LSTM, Dense
from tensorflow.keras.optimizers import Adam


def create_tfidf_vectorizer(max_features=10000):
    return TfidfVectorizer(max_features=max_features)


def create_logistic_regression(random_state=42):
    return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)


def train_tfidf_model(train_texts, train_labels, max_features=10000, random_state=42):
    vectorizer = create_tfidf_vectorizer(max_features)
    X_train = vectorizer.fit_transform(train_texts)
    model = create_logistic_regression(random_state)
    model.fit(X_train, train_labels)
    return vectorizer, model


def create_rnn_model(vocab_size, max_length, embedding_dim=128, units=64, learning_rate=0.001):
    model = Sequential([
        Input(shape=(max_length,)),
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True),
        SimpleRNN(units=units),
        Dense(6, activation="softmax"),
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def create_lstm_model(vocab_size, max_length, embedding_dim=128, units=64, learning_rate=0.001):
    model = Sequential([
        Input(shape=(max_length,)),
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True),
        LSTM(units=units),
        Dense(6, activation="softmax"),
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
