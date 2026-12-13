"""Errores de dominio con el código HTTP que debe ver el cliente."""


class PortfolioError(Exception):
    """Error controlado. El mensaje es apto para la respuesta de la API."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class InvalidFileError(PortfolioError):
    """El archivo no se puede leer como CSV."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class InfeasiblePortfolioError(PortfolioError):
    """Los datos o los límites no admiten un portafolio plenamente invertido."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=422)


class OptimizationError(PortfolioError):
    """El solver no produjo una solución que cumpla las restricciones."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=422)
