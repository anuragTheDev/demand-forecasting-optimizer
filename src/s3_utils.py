import io
import boto3
import pandas as pd

BUCKET_NAME = "anurag-demand-forecast-2026"
s3 = boto3.client("s3")


def upload_csv_to_s3(local_path: str, s3_key: str) -> None:
    s3.upload_file(local_path, BUCKET_NAME, s3_key)
    print(f"Uploaded {local_path} to s3://{BUCKET_NAME}/{s3_key}")


def read_csv_from_s3(s3_key: str) -> pd.DataFrame:
    obj = s3.get_object(Bucket=BUCKET_NAME, Key=s3_key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


if __name__ == "__main__":
    upload_csv_to_s3("data/retail_store_inventory.csv", "raw/retail_store_inventory.csv")

    df = read_csv_from_s3("raw/retail_store_inventory.csv")
    print(f"Successfully read {len(df):,} rows from S3!")
    print("Columns:", list(df.columns))
    print(df.head(3))
