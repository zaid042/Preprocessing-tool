import logging
import zipfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = 200          # reject huge files
MAX_UNCOMPRESSED_MB = 1000      # protects against zip bombs (.xlsx is a zip)
CSV_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")

# First bytes ("magic numbers") each binary format must start with
MAGIC_BYTES = {
    ".xlsx": b"PK\x03\x04",
    ".xls": b"\xd0\xcf\x11\xe0",
    ".parquet": b"PAR1",
}
SUPPORTED = {".csv", ".tsv", ".xlsx", ".xls", ".parquet"}


def _validate_file(path, allowed_dir=None, max_size_mb=MAX_FILE_SIZE_MB):
    path = Path(path)

    if path.is_symlink():
        raise PermissionError("Symbolic links are not allowed.")

    try:
        resolved = path.resolve(strict=True)  # also normalises "../" tricks
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {path}") from None

    if not resolved.is_file():
        raise ValueError(f"Not a regular file: {path}")

    # Block path traversal: file must live inside the allowed folder
    if allowed_dir is not None:
        try:
            resolved.relative_to(Path(allowed_dir).resolve())
        except ValueError:
            raise PermissionError("Access outside the allowed directory is denied.") from None

    ext = resolved.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext}")

    size_mb = resolved.stat().st_size / (1024 * 1024)
    if size_mb > max_size_mb:
        raise ValueError(f"File too large: {size_mb:.1f} MB (limit {max_size_mb} MB)")
    if resolved.stat().st_size == 0:
        raise ValueError("File is empty.")

    # Check the real content matches the extension (catches renamed files)
    magic = MAGIC_BYTES.get(ext)
    if magic:
        with resolved.open("rb") as f:
            if not f.read(len(magic)) == magic:
                raise ValueError(f"File content does not match the {ext} format.")

    # Zip-bomb check for .xlsx
    if ext == ".xlsx":
        with zipfile.ZipFile(resolved) as z:
            total = sum(i.file_size for i in z.infolist()) / (1024 * 1024)
            if total > MAX_UNCOMPRESSED_MB:
                raise ValueError("Suspicious file: uncompressed size is too large.")

    return resolved, ext


def load_data(path, allowed_dir=None, max_rows=None, **kwargs):
    """Safely load csv/tsv/xlsx/xls/parquet into a DataFrame.

    allowed_dir: only files inside this folder can be loaded.
    max_rows:    raise an error if the data has more rows than this.
    kwargs:      passed to the pandas reader (e.g. sheet_name="Sales").
    """
    resolved, ext = _validate_file(path, allowed_dir)
    logger.info("Loading %s", resolved.name)  # log the name, not full path/data

    if ext in (".csv", ".tsv"):
        if ext == ".tsv":
            kwargs.setdefault("sep", "\t")
        df = None
        for enc in CSV_ENCODINGS:
            try:
                df = pd.read_csv(resolved, encoding=enc, **kwargs)
                break
            except UnicodeDecodeError:
                logger.warning("Encoding %s failed, trying next", enc)
        if df is None:
            raise ValueError("Could not decode the file with any supported encoding.")
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(resolved, **kwargs)
    else:  # .parquet
        df = pd.read_parquet(resolved, **kwargs)

    if max_rows is not None and len(df) > max_rows:
        raise ValueError(f"Too many rows: {len(df)} (limit {max_rows})")
    if df.empty:
        raise ValueError("The file contains no data.")

    return df