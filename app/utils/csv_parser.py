"""Lectura en memoria del CSV de retornos diarios."""

import csv
import io

import numpy as np
import pandas as pd

from app.core.config import MAX_ASSETS, MIN_OBSERVATIONS
from app.core.exceptions import InfeasiblePortfolioError, InvalidFileError

DATE_COLUMN_NAMES = frozenset(
    {"date", "fecha", "datetime", "timestamp", "dates", "fechas", "dia", "día"}
)


def parse_returns_csv(content: bytes) -> pd.DataFrame:
    """Devuelve retornos simples diarios, una columna por ticker.

    La primera fila es el encabezado. Si hay una columna de fecha, se excluye.
    Los valores son decimales: 0.01 significa 1% y -0.02 significa -2%.
    """
    if content is None or not content.strip():
        raise InvalidFileError("El archivo CSV está vacío.")
    if b"\x00" in content[:1024] and not content.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise InvalidFileError("El archivo no es un CSV de texto.")

    text = _decode(content)
    delimiter = _detect_delimiter(text)
    header = _read_header(text, delimiter)
    frame = _read_frame(text, delimiter).dropna(how="all")
    if frame.empty:
        raise InvalidFileError("El archivo CSV no contiene observaciones.")
    if len(header) != frame.shape[1]:
        raise InvalidFileError("El encabezado del CSV no coincide con las columnas de datos.")

    date_positions = _date_positions(frame, header)
    _reject_duplicate_dates(frame, date_positions)
    tickers = _asset_names(header, date_positions)
    if len(tickers) > MAX_ASSETS:
        raise InfeasiblePortfolioError(
            f"El universo supera el máximo de {MAX_ASSETS} activos admitido por esta versión."
        )

    asset_frame = frame.drop(frame.columns[date_positions], axis=1)
    numeric = pd.DataFrame(index=asset_frame.index)
    for column, ticker in zip(asset_frame.columns, tickers, strict=True):
        numeric[ticker] = _to_numeric_series(asset_frame[column], ticker)

    if len(numeric) < MIN_OBSERVATIONS:
        raise InfeasiblePortfolioError(
            "Se requieren al menos "
            f"{MIN_OBSERVATIONS} observaciones por activo para estimar la covarianza. "
            "Un historial más largo produce estimaciones más estables."
        )
    return numeric


def _decode(content: bytes) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("latin-1")


def _detect_delimiter(text: str) -> str:
    first_line = text.splitlines()[0] if text.splitlines() else text
    counts = {",": first_line.count(","), ";": first_line.count(";"), "\t": first_line.count("\t")}
    delimiter, score = max(counts.items(), key=lambda item: item[1])
    return delimiter if score > 0 else ","


def _read_header(text: str, delimiter: str) -> list[str]:
    try:
        header = next(csv.reader(io.StringIO(text), delimiter=delimiter))
    except StopIteration as exc:
        raise InvalidFileError("El archivo CSV está vacío.") from exc
    except csv.Error as exc:
        raise InvalidFileError("No se pudo interpretar el archivo como CSV.") from exc
    return [cell.strip() for cell in header]


def _read_frame(text: str, delimiter: str) -> pd.DataFrame:
    try:
        return pd.read_csv(io.StringIO(text), sep=delimiter)
    except pd.errors.EmptyDataError as exc:
        raise InvalidFileError("El archivo CSV está vacío.") from exc
    except (pd.errors.ParserError, ValueError) as exc:
        raise InvalidFileError("No se pudo interpretar el archivo como CSV.") from exc


def _date_positions(frame: pd.DataFrame, header: list[str]) -> list[int]:
    positions: list[int] = []
    for index, column in enumerate(frame.columns):
        raw_name = header[index].strip().lower()
        pandas_name = str(column).strip().lower()
        if raw_name in DATE_COLUMN_NAMES or pandas_name in DATE_COLUMN_NAMES:
            positions.append(index)
            continue
        unnamed = raw_name == "" or pandas_name.startswith("unnamed:")
        if index == 0 and _looks_like_dates(frame[column]):
            positions.append(index)
            continue
        if unnamed and (_looks_like_dates(frame[column]) or _is_row_index(frame[column])):
            positions.append(index)
    return positions


def _looks_like_dates(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        return False
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    return bool(parsed.notna().mean() >= 0.9)


def _is_row_index(series: pd.Series) -> bool:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any() or len(numeric) < 2:
        return False
    diffs = np.diff(numeric.to_numpy(dtype=float))
    return bool(np.all(diffs > 0) and np.all(np.isclose(diffs, diffs[0])))


def _reject_duplicate_dates(frame: pd.DataFrame, positions: list[int]) -> None:
    for index in positions:
        column = frame.columns[index]
        parsed = pd.to_datetime(frame[column], errors="coerce", format="mixed")
        values = parsed if parsed.notna().all() else frame[column].astype(str).str.strip()
        if values.duplicated().any():
            label = str(column).strip() or "fecha"
            raise InvalidFileError(f"La columna de fecha '{label}' contiene fechas duplicadas.")


def _asset_names(header: list[str], date_positions: list[int]) -> list[str]:
    excluded = set(date_positions)
    tickers = [name.strip() for index, name in enumerate(header) if index not in excluded]
    if not tickers:
        raise InvalidFileError("El CSV no contiene columnas de activos.")
    if any(not ticker for ticker in tickers):
        raise InvalidFileError("El CSV contiene un encabezado de ticker vacío.")
    if len(set(tickers)) != len(tickers):
        raise InvalidFileError("El CSV contiene tickers duplicados.")
    return tickers


def _to_numeric_series(series: pd.Series, column: str) -> pd.Series:
    as_text = series.astype(str).str.strip()
    if as_text.str.contains("%", regex=False).any():
        raise InfeasiblePortfolioError(
            f"La columna '{column}' contiene porcentajes. "
            "Los retornos deben venir en decimal, por ejemplo 0.01 para un 1%."
        )
    converted = pd.to_numeric(as_text, errors="coerce")
    if converted.isna().any():
        converted = pd.to_numeric(as_text.str.replace(",", ".", regex=False), errors="coerce")
    values = converted.to_numpy(dtype=float)
    if converted.isna().any() or not np.all(np.isfinite(values)):
        raise InfeasiblePortfolioError(
            f"La columna '{column}' contiene valores nulos, no numéricos o no finitos."
        )
    return converted
