import numpy as np
import pandas as pd
import pytest

from app.core.exceptions import InfeasiblePortfolioError, InvalidFileError
from app.utils.csv_parser import parse_returns_csv


def _parse(text: str) -> pd.DataFrame:
    return parse_returns_csv(text.encode("utf-8"))


def test_parses_tickers_and_drops_named_date_column():
    frame = _parse(
        "date,AAPL,MSFT\n"
        "2026-01-01,0.01,0.005\n"
        "2026-01-02,-0.004,0.002\n"
    )

    assert list(frame.columns) == ["AAPL", "MSFT"]
    assert frame.iloc[0, 0] == pytest.approx(0.01)
    assert len(frame) == 2


def test_accepts_fecha_header_and_negative_returns():
    frame = _parse(
        "fecha,AAPL,MSFT\n"
        "2026-01-01,-0.02,0.001\n"
        "2026-01-02,0.003,-0.004\n"
    )

    assert list(frame.columns) == ["AAPL", "MSFT"]
    assert frame.iloc[0]["AAPL"] == pytest.approx(-0.02)


def test_drops_unnamed_date_index():
    frame = _parse(
        ",AAPL,MSFT\n"
        "2026-01-01,0.01,0.02\n"
        "2026-01-02,-0.01,0.01\n"
    )

    assert list(frame.columns) == ["AAPL", "MSFT"]


def test_accepts_semicolon_and_comma_decimals():
    frame = _parse(
        "fecha;AAPL;MSFT\n"
        "2026-01-01;0,01;-0,02\n"
        "2026-01-02;0,003;0,004\n"
    )

    assert frame.iloc[0]["AAPL"] == pytest.approx(0.01)
    assert frame.iloc[0]["MSFT"] == pytest.approx(-0.02)


def test_strips_utf8_bom():
    content = "date,AAPL\n2026-01-01,0.01\n2026-01-02,0.02\n".encode("utf-8-sig")
    frame = parse_returns_csv(content)

    assert list(frame.columns) == ["AAPL"]


def test_rejects_empty_file():
    with pytest.raises(InvalidFileError):
        parse_returns_csv(b"   \n")


def test_rejects_binary_content():
    with pytest.raises(InvalidFileError):
        parse_returns_csv(b"\x00\x01\x02no es csv")


def test_rejects_duplicate_dates():
    with pytest.raises(InvalidFileError, match="duplicadas"):
        _parse(
            "date,AAPL,MSFT\n"
            "2026-01-01,0.01,0.02\n"
            "2026-01-01,-0.01,0.01\n"
        )


def test_rejects_duplicate_tickers():
    with pytest.raises(InvalidFileError, match="duplicados"):
        _parse("AAPL,AAPL\n0.01,0.02\n-0.01,0.03\n")


def test_rejects_nan_and_non_numeric_values():
    with pytest.raises(InfeasiblePortfolioError):
        _parse("AAPL,MSFT\n0.01,0.02\nnan,0.01\n")
    with pytest.raises(InfeasiblePortfolioError):
        _parse("AAPL,MSFT\n0.01,abc\n0.02,0.01\n")


def test_rejects_infinity_and_percentages():
    with pytest.raises(InfeasiblePortfolioError):
        _parse("AAPL,MSFT\ninf,0.01\n0.02,0.01\n")
    with pytest.raises(InfeasiblePortfolioError, match="decimal"):
        _parse("AAPL,MSFT\n1%,0.01\n0.02,0.01\n")


def test_rejects_a_single_observation():
    with pytest.raises(InfeasiblePortfolioError, match="observaciones"):
        _parse("AAPL,MSFT\n0.01,0.02\n")


def test_keeps_original_ticker_names():
    frame = _parse("BRK.B,^GSPC\n0.01,0.002\n-0.004,0.001\n")

    assert list(frame.columns) == ["BRK.B", "^GSPC"]
    assert np.isfinite(frame.to_numpy()).all()
