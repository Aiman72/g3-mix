from lib.audio.render.matcher.utils import BitDepthInfo, resample_audio, get_audio_subtype
from lib.audio.render.track import RenderTrack
from lib.audio.render.config import RenderAudioConfig
from lib.models.track.base import TrackRole
from lib.audio.render.matcher.config import MatcherDefaults, MatcherConfig

from typing import List, TypedDict
from pathlib import Path
import soundfile as sf
import numpy as np

from lib.app_logger import get_logger
logger = get_logger(__name__)

class DubbedAudioResult(TypedDict):
    dubbed_mix: str # Ch1+2
    dialog_mix: str # Ch3+4
    music_and_fx: List[str] # Ch5+6 / Ch7+8

USE_UNITY_GAIN_MIX = True

def get_multichannel_dub_mix(
    tracks: List[RenderTrack],
    config: RenderAudioConfig,
    export_dir: Path,
    matcher_config: MatcherConfig = MatcherConfig(),
) -> DubbedAudioResult:
    """
    Generate multichannel dubbed mix with acoustic matching and M&E support.
    Args:
        tracks: List of rendered tracks including reference and dubbed audio
        config: Audio rendering configuration
        export_dir: Directory for output files that will actually be used!
        matcher_config: Configuration for acoustic matching
    Returns:
        DubbedAudioResult with paths to output files
    """
    from lib.audio.render.matcher.utils import get_bit_depth_info, validate_tracks_exist, extract_mne_tracks
    from lib.audio.render.matcher.audio_matcher import match_speaker_segments, consolidate_matched_segments

    logger.info(f"""
        👉 Generating multichannel dubbed mix with acoustic matching and M&E support...
            - config: {config}
            - matcher_config: {matcher_config}
            - export_dir: {export_dir}
    """)

    # Validate tracks and check bit depths
    try:
        validate_tracks_exist(tracks)
        bit_depth_info: BitDepthInfo = get_bit_depth_info(tracks)
    except Exception as e:
        error_msg = f"❌ Validation failed. {e}"
        logger.error(error_msg)
        raise ValueError(error_msg) from e
    
    # Determine target bit depth
    target_bit_depth = bit_depth_info["target_bit_depth"]
    
    logger.info(f"- Target bit depth: {target_bit_depth}bit")
    
    #
    # Phase 1: Process all dialogue segments with acoustic matching
    #
    logger.info("🎯 Phase 1: Acoustic Matching")
    
    matched_segments_dir: Path = export_dir / "media" / "matched"
    matching_stats = match_speaker_segments(
        tracks,
        TrackRole.OV_DIALOG,
        bit_depth_info,
        matched_segments_dir,
        matcher_config
    )
    
    #
    # Phase 2: Consolidate matched segments
    #
    logger.info("🎵 Phase 2: Consolidation")
    dubbed_dialog_path, consolidation_stats = consolidate_matched_segments(
        tracks, 
        matched_segments_dir, 
        config.sample_rate,
        export_dir
    )
    
    #
    # Phase 3: Extract M&E tracks
    #
    logger.info("🎶 Phase 3: M&E Extraction")
    mne_paths: List[str] = extract_mne_tracks(
        tracks, 
        export_dir, 
        config.sample_rate, 
        target_bit_depth
    )
    
    #
    # Phase 4: Create multichannel master
    #
    logger.info("📀 Phase 4: Multichannel Master Creation")
    
    dubbed_mix_path = create_multichannel_master(
        dubbed_dialog_path,
        mne_paths,
        export_dir,
        config.sample_rate,
        target_bit_depth
    )
    
    # Generate final summary
    logger.info("\n" + "="*30)
    logger.info("📊 FINAL SUMMARY")
    logger.info("="*30)
    logger.info(f"✅ Matched: {matching_stats['processed_segments']}/{matching_stats['total_segments']} segments")
    logger.info(f"✅ Dubbed Dialog Consolidated: {consolidation_stats['processed_segments']} segments")
    logger.info(f"🎶 M&E Tracks: {len(mne_paths)}")
    logger.info(f"🔊 Peak Level: {consolidation_stats['peak_level']:.3f} ({consolidation_stats['peak_level_db']:.1f} dB)")
    logger.info(f"💾 Bit Depth: {target_bit_depth}bit")
    logger.info(f"⏱️ Total Time: {matching_stats['processing_time_seconds']:.1f}s")
    if dubbed_mix_path:
        logger.info(f"📀 Dubbed Mix (Multichannel Master): {dubbed_mix_path}")
    logger.info("\n" + "="*30)
    
    return DubbedAudioResult(
        dubbed_mix=dubbed_mix_path if dubbed_mix_path else dubbed_dialog_path,
        dialog_mix=dubbed_dialog_path,
        music_and_fx=mne_paths
    )

def create_multichannel_master(
    dubbed_dialog_path: str,
    mne_paths: List[str],
    output_dir: Path,
    sample_rate: int,
    bit_depth: int = MatcherDefaults.DEFAULT_BIT_DEPTH
) -> str:
    """
    Create a multichannel master file with dubbed dialogue, translated dialogue, and M&E.
    
    Channel layout:
    - Ch 1-2: Dubbed mix (stereo or dual mono)
    - Ch 3-4: Dubbed dialogue (stereo or dual mono)
    - Ch 5-6: M&E 1 (stereo)
    - Ch 7-8: M&E 2 (stereo) if available
    
    Args:
        dubbed_dialog_path: Path to consolidated dubbed dialogue
        mne_paths: List of M&E track paths
        output_dir: Output directory
        sample_rate: Sample rate
        bit_depth: Bit depth for output
        
    Returns:
        Path to multichannel master file (dubbed mix / Ch 1-2)
    """
    logger.info("🎬 Creating multichannel master")
    
    # Load dubbed audio mix
    dubbed_dialog_audio, dubbed_sr = sf.read(dubbed_dialog_path)
    if dubbed_sr != sample_rate:
        dubbed_dialog_audio = resample_audio(dubbed_dialog_audio, dubbed_sr, sample_rate)
    logger.info(f"- Dubbed dialog audio: {len(dubbed_dialog_audio) / dubbed_sr:.1f} seconds")
    
    # Ensure stereo for channel 3-4
    if len(dubbed_dialog_audio.shape) == 1:
        logger.info("- Dubbed dialog audio is mono, converting to stereo")
        dubbed_dialog_stereo = np.stack([dubbed_dialog_audio, dubbed_dialog_audio], axis=1)
    else:
        logger.info("- Dubbed dialog audio is stereo")
        dubbed_dialog_stereo = dubbed_dialog_audio
    
    # Determine the maximum length
    max_length = len(dubbed_dialog_stereo)
    
    # Process M&E tracks
    logger.info("- Processing M&E tracks")
    mne_stereo_tracks = []
    for mne_path in mne_paths[:2]:  # Maximum 2 M&E tracks (4 channels)
        mne_audio, mne_sr = sf.read(mne_path)
        
        if mne_sr != sample_rate:
            mne_audio = resample_audio(mne_audio, mne_sr, sample_rate)
        logger.info(f"- M&E track: {mne_path}")
        
        # Ensure stereo
        if len(mne_audio.shape) == 1:
            logger.info("- M&E track is mono, converting to stereo")
            mne_stereo = np.stack([mne_audio, mne_audio], axis=1)
        else:
            logger.info("- M&E track is stereo")
            mne_stereo = mne_audio
        
        mne_stereo_tracks.append(mne_stereo)
        max_length = max(max_length, len(mne_stereo))
    
    # Pad all tracks to same length
    def pad_to_length(audio, target_length):
        if len(audio) < target_length:
            padding = target_length - len(audio)
            if len(audio.shape) == 2:
                return np.pad(audio, ((0, padding), (0, 0)), mode='constant')
            else:
                return np.pad(audio, (0, padding), mode='constant')
        return audio[:target_length]
    
    dubbed_dialog_stereo = pad_to_length(dubbed_dialog_stereo, max_length)
    
    # Create multichannel array
    num_channels = 4 + (len(mne_stereo_tracks) * 2)  # 4 for dialogue + M&E channels
    multichannel = np.zeros((max_length, num_channels), dtype=np.float32)
    
    # Assign channels
    multichannel[:, 2:4] = dubbed_dialog_stereo  # Ch 3-4: Dubbed dialog mix
    
    # Add M&E tracks
    channel_offset = 4
    for mne_stereo in mne_stereo_tracks:
        mne_stereo = pad_to_length(mne_stereo, max_length)
        multichannel[:, channel_offset:channel_offset+2] = mne_stereo
        channel_offset += 2
    
    # Add final dubbed mix (mix dubbed dialog audio and M&E audio)
    logger.info("- Creating final dubbed mix (Ch 1-2)")

    if USE_UNITY_GAIN_MIX:
        logger.info("🎛️🔥 Using unity gain mix")
        # TODO: would this create problems with clipping?
        # TODO: make sure limiting becomes a safery net rather than a primary tool!!
        # TODO: using limiter as a primary tool will cause issues with dynamic range
        dubbed_mix_stereo = dubbed_dialog_stereo.copy()
        for i, mne_stereo in enumerate(mne_stereo_tracks):
            mne_padded = pad_to_length(mne_stereo, max_length)
            dubbed_mix_stereo += mne_padded
            logger.info(f"- Mixed M&E track {i+1} into dubbed mix")
    else:
        logger.info("🎛️🔥 Using distributed gain mix")
        # start with dialog at -1.9 dB (~0.8 linear) and distribute remaining 0.2 across M&E tracks
        dialog_gain = 0.8
        dubbed_mix_stereo = dubbed_dialog_stereo.copy() * dialog_gain
        logger.info(f"- Dialog gain: {dialog_gain:.3f} ({20 * np.log10(dialog_gain):.1f} dB)")
        
        if mne_stereo_tracks:
            per_mne_gain = 0.2 / len(mne_stereo_tracks)
            for i, mne_stereo in enumerate(mne_stereo_tracks):
                mne_padded = pad_to_length(mne_stereo, max_length)
                dubbed_mix_stereo += mne_padded * per_mne_gain
                logger.info(f"- Mixed M&E track {i+1} into dubbed mix at {per_mne_gain:.3f} gain ({20 * np.log10(per_mne_gain):.1f} dB)")
        else:
            logger.info("- No M&E tracks to mix")
    
    # Assign the final dubbed mix to channels 1-2
    multichannel[:, 0:2] = dubbed_mix_stereo  # Ch 1-2: Final dubbed mix
    
    # Apply soft limiting to prevent clipping
    max_level = np.max(np.abs(multichannel))
    if max_level > 1.0:
        logger.warning(f"🎚️ Applying soft limiting to multichannel master (peak: {max_level:.3f})")
        multichannel = np.tanh(multichannel * 0.9) / np.tanh(0.9)
    
    # Save multichannel master
    output_path = output_dir / f"multichannel_master_{num_channels}ch.wav"
    
    # Determine if we should use float format based on multichannel array dtype
    is_float = str(multichannel.dtype).startswith('float')
    subtype = get_audio_subtype(bit_depth, is_float)
    
    sf.write(str(output_path), multichannel, sample_rate, subtype=subtype)
    
    logger.info(f"💾 Saved multichannel master: {output_path}")
    logger.info(f"- Channels: {num_channels} ({sample_rate}Hz/{bit_depth}bit)")
    logger.info("- Ch 1-2: Dubbed mix")
    logger.info("- Ch 3-4: Dubbed dialogue")
    for i, mne_path in enumerate(mne_stereo_tracks):
        logger.info(f"- Ch {5+i*2}-{6+i*2}: M&E track {i+1}")
    
    return str(output_path)
