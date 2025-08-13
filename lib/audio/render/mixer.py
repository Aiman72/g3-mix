from lib.audio.render.config import RenderAudioConfig, OVDipConfig
from pydub import AudioSegment
from typing import List, Tuple, Optional
import numpy as np

from lib.audio.render.track import RenderTrack
from lib.audio.audio_utils import convert_to_stereo
from lib.audio.audio_segment import measure_loudness, normalize_loudness

from lib.app_logger import get_logger
logger = get_logger(__name__)

# Dip region = (start_ms, end_ms, dip_amount_db)
DipRegion = Tuple[int, int, float]

MAX_ALLOWED_DIP_DB = -12

def get_ov_dip_timestamps(
    vo_audio: AudioSegment, 
    ov_audio: AudioSegment, 
    config: OVDipConfig,
    cushion_db: float = 3.0,
) -> List[DipRegion]:
    """
    Intelligent cushion-based dipping algorithm that only applies dips when necessary.
    
    This algorithm compares the relative loudness between VO and OV audio in overlapping
    segments and only applies dips when the VO would be masked by the OV audio.
    
    Returns list of dip regions: (start_time_ms, end_time_ms, dip_amount_db)

    dip_amount_db -> positive values
    """
    logger.info(f"👉 Processing cushion-based dip timestamps with {cushion_db}dB cushion...")
    
    dip_regions: List[DipRegion] = []
    step_ms: int = 10  # analysis window step in milliseconds
    window_ms: int = 10  # analysis window size for cushion calculation
    
    vo_active: bool = False
    dip_active: bool = False
    current_dip_start: int = 0
    current_dip_amount: float = 0.0
    
    # ensure both audio segments are the same length
    min_duration: int = min(len(vo_audio), len(ov_audio))
    
    for ms in range(0, min_duration, step_ms):
        # extract small analysis windows for immediate detection
        vo_window: AudioSegment = vo_audio[ms:ms + window_ms]
        ov_window: AudioSegment = ov_audio[ms:ms + window_ms]
        
        # skip if windows are too short
        if len(vo_window) < window_ms // 2 or len(ov_window) < window_ms // 2:
            continue
            
        # measure loudness using dBFS since LUFS is not available for short windows
        vo_loudness: Optional[float] = vo_window.dBFS
        ov_loudness: Optional[float] = ov_window.dBFS
        
        # check if VO is above threshold and active
        vo_above_threshold: bool = vo_loudness > config.vo_thresh_db
        
        if vo_above_threshold:
            vo_active = True
            
            # calculate the loudness difference between VO and OV
            # cushion represents the minimum required distance: OV should be at least cushion_db quieter than VO
            loudness_diff: float = vo_loudness - ov_loudness
            
            # only dip if:
            # 1. OV is not quiet enough relative to VO (difference < cushion)
            # 2. OV has meaningful content (not silence)
            # 3. Either no dip is active OR we need to adapt dip amount for a new VO segment
            needs_dip: bool = (
                loudness_diff < cushion_db and  # OV needs to be quieter relative to VO
                ov_loudness > -40.0             # OV is not essentially silent
            )
            
            if needs_dip:
                # calculate the required dip amount for current VO segment
                target_ov_level: float = vo_loudness - cushion_db
                required_dip_amount: float = ov_loudness - target_ov_level
                units: str = "dBFS"
                
                if not dip_active:
                    # start a new dip
                    dip_start_time: int = max(0, ms - config.dip_in_ms)
                    current_dip_start = dip_start_time
                    current_dip_amount = required_dip_amount
                    dip_active = True
                    # logger.debug(f"- Dip started at {dip_start_time}ms (VO: {vo_loudness:.1f}{units}, OV: {ov_loudness:.1f}{units}, target: {target_ov_level:.1f}{units}, dip: {required_dip_amount:.1f}dB)")
                elif required_dip_amount > current_dip_amount:
                    # if we're already in a dip but need a deeper dip for this new VO segment
                    # logger.debug(f"- Dip amount adjusted at {ms}ms from {current_dip_amount:.1f}dB to {required_dip_amount:.1f}dB (VO: {vo_loudness:.1f}{units})")
                    current_dip_amount = required_dip_amount
        
        else:
            # VO is below threshold
            vo_active = False
        
        # check if we should end an active dip
        if dip_active and (not vo_active or ms >= min_duration - step_ms):
            # look ahead to see if VO will be active again soon
            look_ahead_ms: int = min(config.vo_gap_ms, min_duration - ms)
            if ms + look_ahead_ms < min_duration:
                look_ahead_window: AudioSegment = vo_audio[ms:ms + look_ahead_ms]
                # if no significant VO activity in look-ahead window, end the dip
                if look_ahead_window.dBFS <= config.vo_thresh_db:
                    dip_end_time: int = min(min_duration, ms + config.dip_out_ms)
                    dip_regions.append((current_dip_start, dip_end_time, current_dip_amount))
                    dip_active = False
                    # logger.debug(f"- Dip ended at {dip_end_time}ms")
            else:
                # end of audio reached
                dip_end_time: int = min_duration
                dip_regions.append((current_dip_start, dip_end_time, current_dip_amount))
                dip_active = False
                # logger.debug(f"- Dip ended at {dip_end_time}ms (end of audio)")
    
    # handle case where dip is still active at the end
    if dip_active:
        dip_regions.append((current_dip_start, len(vo_audio), current_dip_amount))
        # logger.debug(f"- Dip ended at {len(vo_audio)}ms (end of audio)")
    
    logger.info(f"- Generated {len(dip_regions)} dip regions with cushion-based algorithm")
    return dip_regions

def get_full_audio_mix(
    vo: List[RenderTrack], 
    ov: List[RenderTrack] | AudioSegment, 
    config: RenderAudioConfig
) -> AudioSegment:
    """
    Creates full mixed audio with intelligent cushion-based dipping and VO-only normalization.
    
    This new approach:
    1. Mixes all VO tracks into one audio
    2. Measures loudness of OV mixed tracks
    3. Adjusts VO audio loudness to match OV when needed for dipping analysis
    4. Applies intelligent cushion-based dipping that only dips when necessary
    5. Normalizes only the VO audio to reference level
    
    Args:
        vo: List of dialog audio tracks
        ov: List of background audio tracks or single audio
        config: Render audio configuration
        
    Returns:
        Mixed audio segment with intelligent dipping applied
    """
    logger.info("👉 Creating full mixed audio with cushion-based dipping...")
    
    if len(vo) == 0:
        error_msg = "❌ No dialog VO audio tracks provided!"
        logger.error(error_msg)
        raise ValueError(error_msg)
    if isinstance(ov, list) and len(ov) == 0:
        error_msg = "❌ No background OV audio tracks provided!"
        logger.error(error_msg)
        raise ValueError(error_msg)
    if isinstance(ov, AudioSegment) and ov.duration_seconds == 0:
        error_msg = "❌ Background OV audio is empty!"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    #
    # step 1: mix all VO tracks into one audio
    #
    logger.info("🎤🎚️ Step 1: Mixing VO tracks...")
    longest_vo: RenderTrack = max(vo, key=lambda t: t.duration_ms)
    vo_mixed_audio: AudioSegment = AudioSegment.silent(
        duration=longest_vo.duration_ms,
        frame_rate=longest_vo.audio.frame_rate,
    )
    
    for item in vo:
        logger.info(f"- Mixing VO track {item.track.name} (channels: {item.audio.channels})")
        if item.audio.channels != 2:
            logger.info(f"- Converting VO track {item.track.name} to stereo")
            item.audio = convert_to_stereo(item.audio)
        vo_mixed_audio = vo_mixed_audio.overlay(item.audio)
    
    logger.info(f"- VO mixed audio created, duration = {len(vo_mixed_audio)}ms")
    
    #
    # step 2: mix background OV audio tracks
    #
    logger.info("🎶🎚️ Step 2: Mixing OV tracks...")
    if isinstance(ov, list) and all(isinstance(item, RenderTrack) for item in ov):
        longest_ov: RenderTrack = max(ov, key=lambda t: t.duration_ms)
        ov_mixed_audio: AudioSegment = AudioSegment.silent(
            duration=longest_ov.duration_ms,
            frame_rate=longest_ov.audio.frame_rate,
        )
        
        for item in ov:
            logger.info(f"- Mixing OV track {item.track.name} (channels: {item.audio.channels})")
            if item.audio.channels != 2:
                logger.info(f"- Converting OV track {item.track.name} to stereo")
                item.audio = convert_to_stereo(item.audio)
            ov_mixed_audio = ov_mixed_audio.overlay(item.audio)
    else:
        ov_mixed_audio: AudioSegment = ov
    
    logger.info(f"- OV mixed audio created, duration = {len(ov_mixed_audio)}ms")
    
    #
    # step 3: measure loudness and always match VO to OV for dipping analysis
    #
    logger.info("🎚️ Step 3: Analyzing and matching VO loudness to OV loudness for dipping...")
    
    # measure loudness using LUFS
    vo_lufs: Optional[float] = measure_loudness(vo_mixed_audio)
    ov_lufs: Optional[float] = measure_loudness(ov_mixed_audio)
    
    # fallback to dBFS if LUFS measurement fails
    if vo_lufs is None or ov_lufs is None:
        logger.warning("- LUFS measurement failed, using dBFS instead")
        vo_loudness: float = vo_mixed_audio.dBFS
        ov_loudness: float = ov_mixed_audio.dBFS
        lufs_available: bool = False
    else:
        vo_loudness: float = vo_lufs
        ov_loudness: float = ov_lufs
        lufs_available: bool = True
    
    units: str = "LUFS" if lufs_available else "dBFS"
    logger.info(f"- Original loudness - VO: {vo_loudness:.1f}{units}, OV: {ov_loudness:.1f}{units}")
    
    # always match VO loudness to OV loudness for dipping analysis
    adjustment_db: float = ov_loudness - vo_loudness
    vo_for_analysis: AudioSegment = vo_mixed_audio + adjustment_db
    logger.info(f"- Matching VO loudness to OV by adjusting {adjustment_db:.1f}dB for dipping analysis")

    vo_lufs = measure_loudness(vo_for_analysis)
    ov_lufs = measure_loudness(ov_mixed_audio)
    logger.info(f"- Loudness after matching: VO: {vo_lufs:.1f} LUFS, OV: {ov_lufs:.1f} LUFS")
    
    #
    # step 4: apply intelligent cushion-based dipping
    #
    if config.ov_dip_enable:
        logger.info("📊🎚️ Step 4: Applying cushion-based dipping...")
        
        # ensure both audio segments are the same length for analysis
        max_duration: int = max(len(vo_for_analysis), len(ov_mixed_audio))
        if len(vo_for_analysis) < max_duration:
            vo_for_analysis = vo_for_analysis + AudioSegment.silent(
                duration=max_duration - len(vo_for_analysis),
                frame_rate=vo_for_analysis.frame_rate
            )
        if len(ov_mixed_audio) < max_duration:
            ov_mixed_audio = ov_mixed_audio + AudioSegment.silent(
                duration=max_duration - len(ov_mixed_audio),
                frame_rate=ov_mixed_audio.frame_rate
            )
        
        # get cushion-based dip timestamps
        dip_regions: List[DipRegion] = get_ov_dip_timestamps(
            vo_for_analysis, 
            ov_mixed_audio, 
            config.ov_dip_config,
            config.ov_dip_config.dip_db
        )
        
        if dip_regions:
            logger.info(f"- Applying {len(dip_regions)} dip regions...")
            ov_mixed_audio = apply_ov_dips(
                audio=ov_mixed_audio,
                dip_regions=dip_regions,
                dip_in_ms=config.ov_dip_config.dip_in_ms,
                dip_out_ms=config.ov_dip_config.dip_out_ms,
                dip_db_max=config.ov_dip_config.dip_db_max
            )
        else:
            logger.info("- No dipping required - VO and OV levels are well balanced")
    
    #
    # step 5: create mix of VO and OV
    #
    logger.info("🎚️▶️ Step 5: Creating VO and OV audio mix...")

    # ensure both segments are the same length for mixing
    final_duration: int = max(len(vo_mixed_audio), len(ov_mixed_audio))
    
    if len(vo_mixed_audio) < final_duration:
        vo_mixed_audio = vo_mixed_audio + AudioSegment.silent(
            duration=final_duration - len(vo_mixed_audio),
            frame_rate=vo_mixed_audio.frame_rate
        )
    if len(ov_mixed_audio) < final_duration:
        ov_mixed_audio = ov_mixed_audio + AudioSegment.silent(
            duration=final_duration - len(ov_mixed_audio),
            frame_rate=ov_mixed_audio.frame_rate
        )
    
    mixed_audio: AudioSegment = ov_mixed_audio.overlay(vo_mixed_audio)

    #
    # step 6: normalize to target loudness
    #
    loudness_tolerance = 0.5
    max_iterations = 5
    iteration = 0

    if config.normalize:
        logger.info("🎚️😎 Step 6: Normalizing to target loudness...")
        target_lufs: float = config.normalize_config.target_db
        logger.info(f"🎯 Target loudness for final mix: {target_lufs} LUFS")

        initial_mix_loudness = measure_loudness(mixed_audio)
        logger.info(f"- Initial mix loudness: {initial_mix_loudness:.2f} LUFS (target: {target_lufs:.2f} LUFS)")
        
        # check if mix is within acceptable range (±0.5 dB)
        loudness_error = abs(initial_mix_loudness - target_lufs)
        
        if loudness_error <= loudness_tolerance:
            logger.info(f"- Mix loudness is within tolerance ({loudness_error:.2f} dB error), no adjustment needed")
            return mixed_audio
        
        logger.info(f"- Mix loudness outside tolerance ({loudness_error:.2f} dB error), adjusting VO gain...")
        
        # calculate required VO adjustment
        # since we're overlaying VO on OV, we need to adjust VO to achieve target mix loudness
        vo_adjustment_db = target_lufs - initial_mix_loudness
        logger.info(f"- Applying {vo_adjustment_db:.2f} dB adjustment to VO")
        
        # apply adjustment to VO
        vo_adjusted = vo_mixed_audio.apply_gain(vo_adjustment_db)
        
        # create final mix with adjusted VO
        mixed_audio = ov_mixed_audio.overlay(vo_adjusted)
        
        # verify final mix loudness
        final_mix_loudness = measure_loudness(mixed_audio)
        final_error = abs(final_mix_loudness - target_lufs)
        
        logger.info(f"- Final mix loudness: {final_mix_loudness:.2f} LUFS (error: {final_error:.2f} dB)")
        
        # if still not within tolerance, try iterative adjustment
        while final_error > loudness_tolerance and iteration < max_iterations:
            iteration += 1
            logger.info(f"- Iteration {iteration}: Fine-tuning VO adjustment...")
            
            # calculate additional adjustment needed
            additional_adjustment = target_lufs - final_mix_loudness
            logger.info(f"- Applying additional {additional_adjustment:.2f} dB adjustment to VO")
            
            # apply additional adjustment
            vo_adjusted = vo_adjusted.apply_gain(additional_adjustment)
            
            # create new mix
            mixed_audio = ov_mixed_audio.overlay(vo_adjusted)
            final_mix_loudness = measure_loudness(mixed_audio)
            final_error = abs(final_mix_loudness - target_lufs)
            
            logger.info(f"- Iteration {iteration} result: {final_mix_loudness:.2f} LUFS (error: {final_error:.2f} dB)")
        
        if final_error <= loudness_tolerance:
            logger.info(f"✅ Successfully normalized mix to target loudness (final error: {final_error:.2f} dB)")
        else:
            logger.warning(f"⚠️ Could not achieve target loudness within tolerance after {max_iterations} iterations (final error: {final_error:.2f} dB)")
    
    return mixed_audio

def apply_ov_dips(
    audio: AudioSegment,
    dip_regions: List[DipRegion],
    dip_in_ms: int = 50,
    dip_out_ms: int = 50,
    dip_db_max: int = MAX_ALLOWED_DIP_DB
) -> AudioSegment:
    """
    Apply variable dips to OV audio based on calculated dip amounts using optimized vectorized operations.
    
    Args:
        audio: The audio segment to apply dips to
        dip_regions: List of (start_ms, end_ms, dip_amount_db) tuples
        dip_in_ms: Fade-in duration in milliseconds
        dip_out_ms: Fade-out duration in milliseconds
        dip_db_max: Maximum allowed dip amount in dB (negative value)
        
    Returns:
        Audio segment with variable dips applied
    """
    if not dip_regions:
        return audio
        
    logger.info(f"Applying {len(dip_regions)} variable dips to OV audio (vectorized)")
    
    # convert to numpy array for efficient processing
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
    sample_rate: int = audio.frame_rate
    channels: int = audio.channels
    
    # create gain envelope (initialized to 1.0 = no change)
    gain_envelope = np.ones(len(samples), dtype=np.float32)
    
    for start_ms, end_ms, dip_amount_db in dip_regions:
        # convert time to sample indices
        start_sample = int(start_ms * sample_rate / 1000) * channels
        end_sample = int(end_ms * sample_rate / 1000) * channels
        
        # ensure indices are within bounds
        start_sample = max(0, min(start_sample, len(samples)))
        end_sample = max(start_sample, min(end_sample, len(samples)))
        
        if start_sample >= end_sample:
            continue
        
        # ensure dip is positive
        dip_amount_db = abs(dip_amount_db)
        dip_db_max = abs(dip_db_max)

        # limit max dip amount
        dip_amount_db = min(dip_amount_db, dip_db_max)

        # calculate gain multiplier for the dip (negative dB = reduction)
        gain_multiplier: float = 10 ** (-dip_amount_db / 20.0)
        
        # calculate fade sample counts
        fade_in_samples: int = int(dip_in_ms * sample_rate / 1000) * channels
        fade_out_samples: int = int(dip_out_ms * sample_rate / 1000) * channels
        
        dip_length: int = end_sample - start_sample
        fade_in_samples = min(fade_in_samples, dip_length // 3)
        fade_out_samples = min(fade_out_samples, dip_length // 3)
        
        # vectorized fade-in (from 1.0 to gain_multiplier)
        if fade_in_samples > 0:
            fade_in_end = start_sample + fade_in_samples
            fade_factors = np.linspace(1.0, gain_multiplier, fade_in_samples)
            gain_envelope[start_sample:fade_in_end] = np.minimum(
                gain_envelope[start_sample:fade_in_end], fade_factors
            )
        
        # vectorized full dip section
        full_dip_start: int = start_sample + fade_in_samples
        full_dip_end: int = end_sample - fade_out_samples
        if full_dip_end > full_dip_start:
            gain_envelope[full_dip_start:full_dip_end] = np.minimum(
                gain_envelope[full_dip_start:full_dip_end], gain_multiplier
            )
        
        # vectorized fade-out (from gain_multiplier to 1.0)
        if fade_out_samples > 0:
            fade_out_start: int = end_sample - fade_out_samples
            fade_factors = np.linspace(gain_multiplier, 1.0, fade_out_samples)
            gain_envelope[fade_out_start:end_sample] = np.minimum(
                gain_envelope[fade_out_start:end_sample], fade_factors
            )
        
        # logger.debug(f"Applied {dip_amount_db:.1f}dB dip from {start_ms}ms to {end_ms}ms")
    
    # apply the gain envelope to all samples at once (vectorized)
    samples = samples * gain_envelope
    
    # convert back to audio segment
    samples = np.clip(samples, -32768, 32767).astype(np.int16)
    modified_data = samples.tobytes()
    
    return audio._spawn(modified_data)
