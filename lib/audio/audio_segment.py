from pydub import AudioSegment
import pyloudnorm as pyln
from typing import Tuple, Optional
import numpy as np

from lib.app_logger import get_logger
logger = get_logger(__name__)

# audio cant be shorter than this for loudness measurement
BLOCK_SIZE_SECONDS = 0.04
def is_audio_too_short(audio: AudioSegment) -> bool:
    min_duration_ms = BLOCK_SIZE_SECONDS * 1000
    return len(audio) < min_duration_ms

def get_norm_factor(sample_width: int) -> float:
    # Ex. 16-bit audio: -32,768 to +32,767, so max positive = 2^15 - 1 = 32,767
    return 2 ** (8 * sample_width - 1) - 1

def has_clipping(
    audio: AudioSegment, threshold: float = 0.999
) -> Tuple[bool, float]:
    """
    Check if audio has clipping based on maximum amplitude.
    
    Args:
        audio: The audio segment to check
        threshold: Normalized threshold to consider as clipping (0.0-1.0)
    
    Returns:
        Tuple of (has_clipping, max_normalized_amplitude)
    """
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
    max_possible = get_norm_factor(audio.sample_width)
    max_amplitude = np.max(np.abs(samples))
    max_normalized = max_amplitude / max_possible
    return max_normalized > threshold, max_normalized

def normalize_loudness(
    audio: AudioSegment,
    target_db: float,
    prevent_clipping: bool = True,
    clipping_threshold: float = 0.95
) -> AudioSegment:
    """
    Normalizes the loudness of an audio segment to a target LKFS db level.
    
    Args:
        audio: The audio segment to normalize
        target_db: Target loudness level in dB LKFS
        prevent_clipping: Whether to apply limiting to prevent clipping
        clipping_threshold: Threshold for clipping prevention (0.0-1.0)
    
    Returns:
        Normalized audio segment
    """
    # check if audio is too short for loudness measurement
    if is_audio_too_short(audio):
        logger.warning(f"⚠️ Audio segment too short ({len(audio)}ms) for loudness normalization. Returning original audio.")
        return audio
        
    measured_db: Optional[float] = measure_loudness(audio)
    if measured_db is None:
        logger.warning("⚠️ Can't measure loudness, returning original audio.")
        return audio
    
    logger.info(f"Normalising audio from {measured_db} dB to {target_db} dB LKFS")
    normalised_audio = audio.apply_gain(target_db - measured_db)
    
    # apply limiter if requested
    if prevent_clipping:
        is_clipping, max_normalized = has_clipping(normalised_audio, clipping_threshold)
        
        if is_clipping:
            reduction_db = 20 * np.log10(clipping_threshold / max_normalized)
            logger.info(f"⏹ Applied limiting to prevent clipping (reduction: {reduction_db:.1f}dB)")
            normalised_audio = normalised_audio.apply_gain(reduction_db)

    normalised_db: float = measure_loudness(normalised_audio)
    logger.info(f"Normalised integrated loudness = {normalised_db} dB. Target = {target_db} dB")
    return normalised_audio

def measure_loudness(audio: AudioSegment) -> Optional[float]:
    """
    Measures integrated loudness of audio segment in dB LUFS
    Returns None if audio is too short to measure.
    """
    if is_audio_too_short(audio):
        logger.warning(f"⚠️ Audio segment too short ({len(audio)}ms) for loudness measurement. Returning None.")
        return None
    
    try:
        samples, sr, sw, channels = to_numpy(audio)
        meter = pyln.Meter(rate=sr, block_size=BLOCK_SIZE_SECONDS)
        return meter.integrated_loudness(samples) # dB LUFS
    except ValueError as e:
        logger.error(f"Error measuring loudness: {str(e)}")
        return None

def to_numpy(audio: AudioSegment) -> Tuple[np.ndarray, int, int, int]:
    """
    Converts to a normalized NumPy array in the range [-1.0, 1.0].
    For multichannel audio, reshapes the array to (samples, channels)
    as required by pyloudnorm.
    """
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
    
    # reshape based on channels for pyloudnorm compatibility
    if audio.channels > 1:
        samples = samples.reshape((-1, audio.channels))
    # for mono, we can keep the (samples,) shape which is also valid for pyloudnorm
    
    # normalize to [-1.0, 1.0] range
    norm_factor = get_norm_factor(audio.sample_width)
    samples /= norm_factor
    return samples, audio.frame_rate, audio.sample_width, audio.channels

def from_numpy(
    samples: np.ndarray, sample_rate: int,
    sample_width: int, channels: int
) -> AudioSegment:
    """
    Converts a normalized NumPy array back to this type.
    """
    norm_factor = get_norm_factor(sample_width)
    int_samples = (samples * norm_factor).astype(np.int16)
    return AudioSegment(
        data=int_samples.tobytes(),
        frame_rate=sample_rate,
        sample_width=sample_width,
        channels=channels
    )