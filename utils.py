# utils.py

import os
import sys
import shutil
import logging
import pydub
from logging.handlers import RotatingFileHandler
from config import AppConfig
from errors import ConfigurationError, AudioProcessingError

class AppUtils:
    """A collection of static utility methods for application setup and file handling."""

    @staticmethod
    def setup_logging():
        """Configures a unified logger for the entire application."""
        file_handler = RotatingFileHandler(os.path.join(AppConfig.LOG_DIR, 'app.log'), maxBytes=1024 * 1024, backupCount=10)
        file_handler.setFormatter(logging.Formatter('[%(asctime)s] %(levelname)s in %(module)s: %(message)s'))
        
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
        
        logger = logging.getLogger('voicepd')
        logger.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        return logger

    @staticmethod
    def configure_ffmpeg_path():
        """Adds the bundled 'bin' directory to the system's PATH."""
        base_dir = AppConfig.BASE_DIR
        bin_path = os.path.join(base_dir, "bin")

        # Fast path: FFmpeg already available on system PATH (common on Linux/macOS)
        ffmpeg_global = shutil.which("ffmpeg")
        ffprobe_global = shutil.which("ffprobe")
        if ffmpeg_global and ffprobe_global:
            print(f"INFO: Using system FFmpeg at '{ffmpeg_global}'.")
            return

        is_windows = sys.platform.startswith('win')
        ffmpeg_exe = os.path.join(bin_path, "ffmpeg.exe" if is_windows else "ffmpeg")
        ffprobe_exe = os.path.join(bin_path, "ffprobe.exe" if is_windows else "ffprobe")

        found_executables = (os.path.exists(ffmpeg_exe) and os.path.exists(ffprobe_exe))
        found_bin_dir = os.path.isdir(bin_path) and ("ffmpeg" in os.listdir(bin_path) or "ffprobe" in os.listdir(bin_path))

        if found_executables or found_bin_dir:
            os.environ["PATH"] = bin_path + os.pathsep + os.environ.get("PATH", "")
            print("INFO: FFMPEG/FFPROBE bin directory added to system PATH.")
        else:
            raise ConfigurationError("Could not find ffmpeg/ffprobe executables in the 'bin' directory. Audio conversion will fail.")


    @staticmethod
    def convert_to_wav(input_path: str, output_path: str, log: logging.Logger) -> bool:
        """Converts any audio file to a standardized WAV format (16kHz, mono)."""
        try:
            pydub.AudioSegment.from_file(input_path).set_channels(1).set_frame_rate(16000).export(output_path, format='wav')
            log.info(f"Successfully converted {os.path.basename(input_path)} to WAV.")
            return True
        except Exception as e:
            log.error(f"Audio conversion failed for {input_path}: {e}")
            raise AudioProcessingError(f"Failed to process audio file: {e}")

    @staticmethod
    def load_samples_from_directory(log: logging.Logger):
        """Scans a directory for audio files and returns a list for the dropdown."""
        supported_formats = ('.wav', '.mp3', '.m4a', '.ogg')
        samples = []
        if not os.path.isdir(AppConfig.AUDIO_FOLDER):
            log.warning(f"Audio sample directory not found at: {AppConfig.AUDIO_FOLDER}")
            return samples

        for i, filename in enumerate(sorted(os.listdir(AppConfig.AUDIO_FOLDER)), 1):
            if filename.lower().endswith(supported_formats):
                clean_name = os.path.splitext(filename)[0].replace('_', ' ').title()
                sample_name = f"Sample {i}: {clean_name}"
                samples.append({'name': sample_name, 'file': filename})
        
        log.info(f"Dynamically loaded {len(samples)} audio samples from '{AppConfig.AUDIO_FOLDER}'.")
        return samples