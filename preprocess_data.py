import pandas as pd
import re
from email import policy
from email.parser import Parser


# Load cleaned dataset
df = pd.read_csv("spam_assassin_cleaned.csv")


def extract_email_text(raw_email):
    try:
        message = Parser(
            policy=policy.default
        ).parsestr(str(raw_email))

        subject = message.get("subject", "") or ""

        body_parts = []

        if message.is_multipart():

            for part in message.walk():

                if part.get_content_type() == "text/plain":

                    try:
                        body_parts.append(
                            part.get_content()
                        )
                    except Exception:
                        pass

        else:

            try:
                body_parts.append(
                    message.get_content()
                )
            except Exception:
                pass

        body = " ".join(body_parts)

        combined = f"{subject} {body}"

        if not combined.strip():
            combined = str(raw_email)

        return combined

    except Exception:
        return str(raw_email)


def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    # Remove email addresses
    text = re.sub(
        r"\S+@\S+",
        " ",
        text
    )

    # Remove non-alphabetic characters
    text = re.sub(
        r"[^a-z\s]",
        " ",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# Extract subject + body
df["email_content"] = df["text"].apply(
    extract_email_text
)


# Clean extracted content
df["processed_text"] = df["email_content"].apply(
    clean_text
)


# Remove empty records
df = df[
    df["processed_text"].str.strip() != ""
]


# Keep required columns
df_processed = df[
    ["processed_text", "target"]
].reset_index(drop=True)


# Save processed dataset
df_processed.to_csv(
    "spam_assassin_processed.csv",
    index=False
)


print("Email preprocessing completed.")
print("Processed rows:", len(df_processed))
print("Saved as: spam_assassin_processed.csv")

print("\nClass distribution:")
print(
    df_processed["target"].value_counts()
)