import io
from typing import Optional, Tuple

import pandas as pd


def read_csv_with_fallback(
    uploaded_file,
    *,
    sep: str,
    encoding: str,
) -> Tuple[pd.DataFrame, str]:
    raw = uploaded_file.getvalue()

    common = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    if encoding == "auto":
        candidates = common
    else:
        candidates = [encoding] + [c for c in common if c != encoding]

    last_err: Optional[Exception] = None
    for enc in candidates:
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, encoding=enc)
            return df, enc
        except Exception as e:
            last_err = e

    raise last_err or RuntimeError("Unknown error while reading CSV.")

