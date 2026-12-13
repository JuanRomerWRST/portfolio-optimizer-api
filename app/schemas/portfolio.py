from pydantic import BaseModel, Field


class OptimalPortfolioResponse(BaseModel):
    optimal_portfolio: dict[str, float] = Field(
        ...,
        description="Peso de cada ticker. Los pesos son no negativos y suman 1.",
    )
