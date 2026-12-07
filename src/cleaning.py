import re
def remove_invalid_rows(df):
    df = df.copy()
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].astype(str).str.strip() != ""]
    return df

def remove_invalid_labels(df, valid_labels=range(6)):
    df = df.copy()
    return df[df["label"].isin(valid_labels)].copy()

def remove_duplicates(df):
    df = df.copy()
    df = df.drop_duplicates()
    label_counts = df.groupby("text")["label"].nunique()
    conflicting_texts = label_counts[label_counts > 1].index
    df = df[~df["text"].isin(conflicting_texts)].copy()
    return df

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_data(df):
    df = df.copy()
    df["text_clean"] = df["text"].apply(clean_text)
    return df


def prepare_dataframe(df):
    df = remove_invalid_rows(df)
    df = remove_invalid_labels(df)
    df = remove_duplicates(df)
    return clean_data(df)
