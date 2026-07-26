# errors.py
"""Custom exceptions for the voice analysis application, providing clear error classification."""

class VoiceAnalysisError(Exception):
    """
    Base exception for all voice analysis application errors.
    All other custom exceptions inherit from this class.
    """
    pass

class ConfigurationError(VoiceAnalysisError):
    """
    Raised when critical external tools (like FFMPEG/FFPROBE)
    or necessary directories are not configured correctly.
    """
    pass

class ModelLoadError(VoiceAnalysisError):
    """
    Raised when an ML model or scaler file cannot be loaded from disk.
    This typically means a required file is missing or corrupted.
    """
    pass

class AudioProcessingError(VoiceAnalysisError):
    """
    Raised when Pydub/FFMPEG fails to convert or process the audio file
    into the standardized WAV format (e.g., unsupported format, corrupted file).
    """
    pass

class FeatureExtractionError(VoiceAnalysisError):
    """
    Raised when Librosa or Parselmouth encounters a critical issue
    and cannot successfully extract features (e.g., audio is too short,
    pitch tracking fails completely due to poor quality).
    """
    pass