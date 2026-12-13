from fastapi import APIRouter, File, Form, UploadFile

from app.core.config import MAX_UPLOAD_BYTES
from app.core.exceptions import InvalidFileError
from app.schemas.portfolio import OptimalPortfolioResponse
from app.services.portfolio_optimizer import optimize_portfolio
from app.utils.csv_parser import parse_returns_csv

router = APIRouter(tags=["optimización"])


@router.post("/optimize-portfolio", response_model=OptimalPortfolioResponse)
async def optimize_portfolio_endpoint(
    file: UploadFile = File(..., description="CSV de retornos diarios. Cada columna es un ticker."),
    risk_level: float = Form(
        ...,
        description="Volatilidad anualizada máxima permitida, en decimal. 1.0 equivale a 100%.",
    ),
    max_weight: float = Form(
        ...,
        description="Peso máximo de cada activo. Debe estar en el intervalo (0, 1].",
    ),
) -> OptimalPortfolioResponse:
    content = await _read_upload(file)
    returns = parse_returns_csv(content)
    weights = optimize_portfolio(returns, risk_level=risk_level, max_weight=max_weight)
    return OptimalPortfolioResponse(optimal_portfolio=weights)


async def _read_upload(file: UploadFile) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise InvalidFileError("El archivo supera el tamaño máximo permitido de 5 MB.")
        chunks.append(chunk)
    return b"".join(chunks)
