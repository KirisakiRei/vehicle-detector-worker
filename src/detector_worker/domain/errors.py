"""Custom domain exceptions for detector_worker."""


class DetectorError(Exception):
    """Base exception for all detector worker errors."""


class ConfigurationError(DetectorError):
    """Raised when worker or camera configuration is missing or invalid."""


class VideoSourceError(DetectorError):
    """Raised when a video file or RTSP stream cannot be opened or read."""


class InferenceError(DetectorError):
    """Raised when model loading or inference fails."""
