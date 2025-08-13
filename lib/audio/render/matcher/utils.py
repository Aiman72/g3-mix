from typing import TypedDict, List, Dict, Any, Optional
import soundfile as sf
from lib.audio.render.matcher.config import MatcherDefaults
from lib.audio.render.track import RenderTrack
from pathlib import Path
from scipy import signal
from lib.models.track.base import Track, TrackRole
import numpy as np
from math import gcd

from lib.app_logger import get_logger
logger = get_logger(__name__)

def get_audio_subtype(bit_depth: int, is_float: bool = False) -> str:
    """
    Get appropriate soundfile subtype based on bit depth and format.
    Args:
        bit_depth: Bit depth (16, 24, 32, 64)
        is_float: Whether the audio is floating point format
    Returns:
        Appropriate subtype string for soundfile
    """
    if is_float:
        if bit_depth == 32:
            return 'FLOAT'  # 32-bit float
        if bit_depth == 64:
            return 'DOUBLE'  # 64-bit float
        # Fallback to 32-bit float for other float formats
        return 'FLOAT'
    else:
        # Integer PCM formats
        if bit_depth in [16, 24, 32]:
            return f'PCM_{bit_depth}'
        # Default fallback
        return 'PCM_24'

class AudioInfo(TypedDict):
    """Audio file information"""
    sample_rate: int
    channels: int
    bit_depth: int
    duration_seconds: float
    format: str
    subtype: str

class BitDepthInfo(TypedDict):
    target_bit_depth: int
    bit_depths: Dict[str, int]
    sample_rates: Dict[str, int]
    inconsistent_tracks: List[str]

def get_audio_info(audio_path: str) -> AudioInfo:
    """
    Get detailed audio file information including bit depth.
    Args:
        audio_path: Path to audio file
    Returns:
        AudioInfo dictionary
    """
    info = sf.info(audio_path)
    
    # detect bit depth from subtype
    subtype = (info.subtype or "").upper()
    bit_depth = MatcherDefaults.DEFAULT_BIT_DEPTH
    
    if any(tag in subtype for tag in ('PCM_U8', 'PCM_S8', 'PCM_8')):
        bit_depth = 8
    elif 'PCM_16' in subtype:
        bit_depth = 16
    elif 'PCM_24' in subtype:
        bit_depth = 24
    elif 'FLOAT' in subtype:
        bit_depth = 32  # 32-bit float
    elif 'DOUBLE' in subtype:
        bit_depth = 64  # 64-bit float
    elif 'PCM_32' in subtype:
        bit_depth = 32  # 32-bit integer PCM
    
    return AudioInfo(
        sample_rate=info.samplerate,
        channels=info.channels,
        bit_depth=bit_depth,
        duration_seconds=info.duration,
        format=info.format,
        subtype=info.subtype,
    )

def resample_audio(
    audio: np.ndarray, 
    original_sr: int, 
    target_sr: int
) -> np.ndarray:
    """
    Resample audio using high-quality polyphase filtering.
    Supports both mono and stereo audio.
    
    Args:
        audio: Input audio (1D for mono, 2D for stereo)
        original_sr: Original sample rate
        target_sr: Target sample rate
        
    Returns:
        Resampled audio with same dimensionality as input
    """
    if original_sr == target_sr:
        return audio
    
    # use GCD optimization to make resampling more memory efficient
    up = target_sr
    down = original_sr
    g = gcd(up, down)
    up //= g
    down //= g
    
    if audio.ndim == 2: # stereo audio
        resampled = np.column_stack([
            signal.resample_poly(audio[:, 0], up, down),
            signal.resample_poly(audio[:, 1], up, down),
        ])
    else: # mono audio
        resampled = signal.resample_poly(audio, up, down)
    
    return resampled

def extract_mne_tracks(
    tracks: List[RenderTrack],
    export_dir: Path,
    sample_rate: int,
    bit_depth: int = MatcherDefaults.DEFAULT_BIT_DEPTH
) -> List[str]:
    """
    Extract and process Music & Effects (M&E) tracks.
    Args:
        tracks: List of all tracks
        export_dir: Directory for output
        sample_rate: Target sample rate
        bit_depth: Target bit depth
    Returns:
        List of paths to M&E audio files
    """
    mne_paths = []
    mne_dir = export_dir
    mne_dir.mkdir(exist_ok=True, parents=True)
    
    logger.info("🎵 Extracting M&E tracks")
    
    # Look for M&E related tracks
    mne_roles = [TrackRole.BG, TrackRole.FG]  # Background and Foreground audio
    
    for track_render in tracks:
        track: Track = track_render.track
        
        # Check if this is an M&E track
        if track.role in mne_roles:
            audio_path: str = track_render.audio if isinstance(track_render.audio, str) else None
            
            if audio_path and Path(audio_path).exists():
                logger.info(f"- Processing M&E track: {track.name} ({track.role})")
                
                try:
                    audio, sr = sf.read(audio_path)
                except Exception as e:
                    logger.warning(f"⚠️ Skipping {track.name}: failed to read audio ({e})")
                    continue
                
                # Get bit depth info
                audio_info = get_audio_info(audio_path)
                logger.info(f"- Source: {sr}Hz/{audio_info['bit_depth']}bit, {audio_info['channels']} channels")
                
                # Resample if needed
                if sr != sample_rate:
                    audio = resample_audio(audio, sr, sample_rate)
                
                # Save M&E track
                output_path = mne_dir / f"{track.name.replace(' ', '_').lower()}_mne.wav"
                
                # Determine if source is float format based on dtype
                is_float = audio_info.get('subtype', '').upper() in ['FLOAT', 'DOUBLE'] or str(audio.dtype).startswith('float')
                subtype = get_audio_subtype(bit_depth, is_float)
                
                sf.write(str(output_path), audio, sample_rate, subtype=subtype)
                
                mne_paths.append(str(output_path))
                logger.info(f"- Saved: {output_path.name} ({sample_rate}Hz/{bit_depth}bit)")
    
    if not mne_paths:
        logger.info("- No M&E tracks found")
    
    return mne_paths

def get_bit_depth_info(tracks: List[RenderTrack]) -> BitDepthInfo:
    """
    Validate tracks and check bit depth consistency.
    Args:
        tracks: List of RenderTrack objects
    Returns:
        Tuple of (is_valid, error_message, bit_depth_info)
    """
    from lib.audio.render.matcher.utils import get_audio_info
    
    logger.info("📳 Checking bit depth consistency for all tracks...")
    bit_depths: Dict[str, int] = {}
    sample_rates: Dict[str, int] = {}
    for track_with_audio in tracks:
        audio_path: Optional[str] = track_with_audio.audio if isinstance(track_with_audio.audio, str) else None
        if audio_path and Path(audio_path).exists():
            audio_info: AudioInfo = get_audio_info(audio_path)
            bit_depths[track_with_audio.track.name] = audio_info['bit_depth']
            sample_rates[track_with_audio.track.name] = audio_info['sample_rate']
    logger.info(f"- Bit depths: \n{bit_depths}")
    logger.info(f"- Sample rates: \n{sample_rates}")
    
    if bit_depths:
        # TODO: shall we take here the highest bit depth?
        logger.info("📳 Finding most common bit depth...")
        bit_depth_values: List[int] = list(bit_depths.values())
        most_common_bit_depth: int = max(set(bit_depth_values), key=bit_depth_values.count)
        logger.info(f"- Most common bit depth: {most_common_bit_depth}bit")
        
        inconsistent_tracks: List[str] = [
            track_name for track_name, depth in bit_depths.items() 
            if depth != most_common_bit_depth
        ]
        
        if inconsistent_tracks:
            logger.warning(f"- Bit depth inconsistency detected. \nInconsistent tracks: {inconsistent_tracks}")
        
        bit_depth_info = BitDepthInfo(
            target_bit_depth=most_common_bit_depth,
            bit_depths=bit_depths,
            sample_rates=sample_rates,
            inconsistent_tracks=inconsistent_tracks
        )
    else:
        logger.warning("⚠️ No audio files had bit depth information. Using default bit depth info.")
        bit_depth_info = BitDepthInfo(
            target_bit_depth=MatcherDefaults.DEFAULT_BIT_DEPTH,
            bit_depths={},
            sample_rates={},
            inconsistent_tracks=[]
        )
    
    logger.info(f"👉 Bit depth info: {bit_depth_info} {'(default)' if bit_depths else ''}")
    return bit_depth_info

def validate_tracks_exist(tracks: List[RenderTrack]):
    """
    Validate the existence of required tracks for acoustic matching.
    Raises value errors.
    """
    reference_tracks: List[RenderTrack] = [t for t in tracks if t.track.role == TrackRole.OV_DIALOG]
    if not reference_tracks:
        error_msg = "❌ No reference track (OV_DIALOG) found. Need original dialogue for acoustic matching."
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    speaker_tracks: List[RenderTrack] = [t for t in tracks if t.track.speaker_id]
    if not speaker_tracks:
        error_msg = "❌ No speaker tracks (with speaker_id) found for dialog. Nothing to process."
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    ref_track: RenderTrack = reference_tracks[0]
    ref_path: Optional[str] = ref_track.audio if isinstance(ref_track.audio, str) else None
    if not ref_path or not Path(ref_path).exists():
        error_msg = f"❌ Reference audio file not found: {ref_path}"
        logger.error(error_msg)
        raise ValueError(error_msg)

    logger.info("✅ All required tracks found for acoustic matching.")