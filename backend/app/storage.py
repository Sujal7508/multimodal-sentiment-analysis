"""Upload raw media to S3 (if configured) so predictions are auditable."""

import uuid

from app.config import get_settings


def upload_media(data: bytes, modality: str, filename: str | None) -> str | None:
    s = get_settings()
    if not s.s3_bucket:
        return None
    import boto3

    key = f"{modality}/{uuid.uuid4()}-{filename or 'upload'}"
    boto3.client("s3", region_name=s.aws_region).put_object(Bucket=s.s3_bucket, Key=key, Body=data)
    return key
