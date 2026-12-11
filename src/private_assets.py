"""Download private deployment files from Google Drive when absent locally."""

import hashlib
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st


def ensure_private_asset(path: Path, name: str) -> Path:
    if path.is_file():
        return path

    try:
        settings = st.secrets["private_assets"]
        file_id = settings[f"{name}_id"]
        expected_digest = settings[f"{name}_sha256"].lower()
        account = dict(st.secrets["google_service_account"])
    except (FileNotFoundError, KeyError) as error:
        raise FileNotFoundError(
            f"Brak pliku {path.name}. Skonfiguruj jego prywatny dostęp w Streamlit Secrets."
        ) from error

    if not re.fullmatch(r"[\w-]+", file_id) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
        raise ValueError(f"Nieprawidłowy identyfikator lub SHA-256 dla {path.name}.")

    from google.auth.exceptions import GoogleAuthError
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account
    from requests import RequestException

    credentials = service_account.Credentials.from_service_account_info(
        account, scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    digest = hashlib.sha256()
    try:
        with AuthorizedSession(credentials) as session:
            with session.get(
                f"https://www.googleapis.com/drive/v3/files/{file_id}",
                params={"alt": "media", "supportsAllDrives": "true"},
                stream=True,
                timeout=(10, 60),
            ) as response:
                response.raise_for_status()
                with NamedTemporaryFile(dir=path.parent, delete=False) as output:
                    temporary_path = Path(output.name)
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        output.write(chunk)
                        digest.update(chunk)
        if digest.hexdigest() != expected_digest:
            raise OSError(f"Suma SHA-256 pobranego pliku {path.name} nie zgadza się.")
        temporary_path.replace(path)
    except (GoogleAuthError, RequestException) as error:
        raise OSError(f"Nie udało się pobrać {path.name} z prywatnego Dysku Google.") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path
