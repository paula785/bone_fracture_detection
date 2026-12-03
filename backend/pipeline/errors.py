"""Typed failures shared by CLI inference and HTTP adapters."""
class AnalysisError(Exception):
    status_code = 500

class ModelUnavailableError(AnalysisError):
    status_code = 503

class InvalidImageError(ValueError, AnalysisError):
    status_code = 400

class UnsupportedImageError(InvalidImageError):
    status_code = 415

class ImageLimitError(InvalidImageError):
    status_code = 413
