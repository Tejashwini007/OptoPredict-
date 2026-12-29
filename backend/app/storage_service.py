
import os
from functools import lru_cache
from supabase import create_client


@lru_cache(maxsize=1)
def get_supabase():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY")

    if not url or not key:
        raise RuntimeError(
            "SUPABASE_URL or SUPABASE_SECRET_KEY is missing."
        )

    return create_client(url, key)


def upload_file(bucket: str, storage_path: str, local_path: str):
    client = get_supabase()

    with open(local_path, "rb") as file:
        return client.storage.from_(bucket).upload(
            path=storage_path,
            file=file,
            file_options={"upsert": "true"},
        )


def download_file(bucket: str, storage_path: str, local_path: str):
    client = get_supabase()

    data = client.storage.from_(bucket).download(storage_path)

    with open(local_path, "wb") as file:
        file.write(data)

    return local_path


def delete_file(bucket: str, storage_path: str):
    client = get_supabase()

    return client.storage.from_(bucket).remove([storage_path])
