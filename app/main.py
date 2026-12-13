from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes.optimizer import router
from app.core.exceptions import PortfolioError

app = FastAPI(
    title="Portfolio Optimizer API",
    version=__version__,
    description=(
        "Estima un portafolio de máximo retorno esperado sujeto a un límite "
        "de volatilidad anualizada y a un peso máximo por activo (Markowitz)."
    ),
)

app.include_router(router)


@app.get("/health", tags=["sistema"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.exception_handler(PortfolioError)
async def handle_portfolio_error(_request: Request, exc: PortfolioError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})
