from lib.audio.render.config import RenderAudioConfig
from pydub import AudioSegment
from lib.audio.audio_utils import export_wav
from pathlib import Path
import os

def export_audio_to_wav(audio: AudioSegment, output_dir: str, name: str, config: RenderAudioConfig) -> str:
    """
    Export an AudioSegment to a WAV file.
        - Sample rate and bit depth are taken from `config`.
        - Channel count is taken from `audio.channels`.
        - Returns the full path to the written WAV file as a string.
    """
    file_path: str = os.path.join(output_dir, f"{name}.wav")

    export_wav(
        audio,
        Path(file_path),
        config.sample_rate,
        config.bit_depth,
        audio.channels
    )

    return file_path
