import fasttext
import pandas as pd
import re

# Read the app description from a CSV file and save as a local parquet file
# Only keep the English descriptions for analysis
# Note: Still requires updating FastText.py line 229 if using newer NumPy versions:
# return labels, np.array(probs, copy=False)

model = fasttext.load_model("lid.176.bin")

def is_english(text):
    if pd.isna(text):
        return False
        
    text = str(text)

    # Replace all newline variants
    text = text.replace("\n", " ").replace("\r", " ")

    # Collapse repeated whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return False

    labels, probs = model.predict(text[:1000])
    lang = labels[0].replace("__label__", "")

    return lang == "en"

input_csv = "your_exported_data.csv"  # Replace with your actual CSV filename
output_parquet = "english_apps_2026.parquet"
batch_size = 5000

english_chunks = []

# Read the CSV in chunks to keep memory usage low, similar to cursor.fetchmany()
for chunk in pd.read_csv(input_csv, chunksize=batch_size, usecols=["app_link", "app_description"]):
    # Apply the language filter to the current chunk
    mask = chunk["app_description"].apply(is_english)
    english_chunks.append(chunk[mask])

# Combine all filtered chunks and export to Parquet
if english_chunks:
    df = pd.concat(english_chunks, ignore_index=True)
else:
    df = pd.DataFrame(columns=["app_link", "app_description"])

df.to_parquet(output_parquet, index=False)
