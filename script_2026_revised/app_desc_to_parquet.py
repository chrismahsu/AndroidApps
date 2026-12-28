import mysql.connector
import fasttext
import pandas as pd
import re

# read the app description from the database and save as a local parquet file
# only keep the English descriptions for analysis
# need to update FastText.py line 229 return labels, np.array(probs, copy=False)

model = fasttext.load_model(
    "lid.176.bin"
)

def is_english(text):
    text = str(text)

    # Replace all newline variants
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")

    # Collapse repeated whitespace
    text = re.sub(r"\s+", " ", text)

    labels, probs = model.predict(text[:1000])

    lang = labels[0].replace(
        "__label__", ""
    )

    return lang == "en"


mydb = mysql.connector.connect(
    host="XXX",
    user="XXX",
    password="XXX",
    database="XXX"
)

cursor = mydb.cursor()

cursor.execute("""
SELECT app_link, app_description
FROM app_details
""")

batch_size = 5000
english_records = []

while True:
    rows = cursor.fetchmany(batch_size)

    if not rows:
        break

    for app_link, desc in rows:
        if is_english(desc):
            english_records.append(
                (app_link, desc)
            )

df = pd.DataFrame(
    english_records,
    columns=[
        "app_link",
        "app_description"
    ]
)

df.to_parquet(
    "english_apps_2026.parquet"
)
