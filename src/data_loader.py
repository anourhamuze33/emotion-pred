import pandas as pd
from datasets import load_dataset


def load_emotion_dataset(dataset_name="dair-ai/emotion"):
    dataset = load_dataset(dataset_name)
    df_train = dataset["train"].to_pandas()
    df_validation = dataset["validation"].to_pandas()
    df_test = dataset["test"].to_pandas()
    return df_train, df_validation, df_test


def add_emotion_names(df, emotion_mapping):
    df = df.copy()
    df["emotion"] = df["label"].map(emotion_mapping)
    return df
