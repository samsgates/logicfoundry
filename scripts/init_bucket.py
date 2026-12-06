import os, time, boto3


def main():
    b = os.environ["LF_BUCKET"]
    client = boto3.client("s3", endpoint_url=os.environ.get("LF_S3_URL"))
    for attempt in range(30):
        try:
            if b not in [v["Name"] for v in client.list_buckets()["Buckets"]]:
                client.create_bucket(Bucket=b)
            client.put_bucket_versioning(
                Bucket=b, VersioningConfiguration={"Status": "Enabled"}
            )
            return
        except Exception:
            if attempt == 29:
                raise
            time.sleep(1)


if __name__ == "__main__":
    main()
