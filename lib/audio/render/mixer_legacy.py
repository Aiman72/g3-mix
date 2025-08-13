from lib.audio.render.config import RenderAudioConfig, OVDipConfig
from pydub import AudioSegment
from typing import List

from lib.audio.render.track import RenderTrack
from lib.audio.audio_utils import convert_to_stereo

from lib.app_logger import get_logger
logger = get_logger(__name__)

def get_ov_dip_timestamps(vo_dialog_audio: AudioSegment, config: OVDipConfig) -> List[int]:
    """
    Process VO dialog track to determine OV dip-in and dip-out timestamps.
    - vo_audio (AudioSegment): The VO dialog audio segment.
    - Returns: List of timestamps in milliseconds for OV dip-in and dip-out moments.
    """

    logger.info("Process VO dialog track to determine OV dip-in and dip-out timestamps...")
    timestamps_ms: List[int] = []

    step_ms = 10  # analysis window step in milliseconds

    vo_above_threshold = False
    last_below_threshold_time = None
    dip_active = False

    for ms in range(0, len(vo_dialog_audio), step_ms):
        step_audio = vo_dialog_audio[ms:ms + step_ms]

        if step_audio.dBFS > config.vo_thresh_db:
            last_below_threshold_time = None 
            vo_above_threshold = True

            if not dip_active:
                # this is the first time going above the threshold, mark dip in moment
                timestamps_ms.append(max(0, ms - config.dip_in_ms))
                dip_active = True

        else:
            if vo_above_threshold:
                # time is the first time going below the threshold after being above
                last_below_threshold_time = ms
                vo_above_threshold = False

            elif last_below_threshold_time is not None:
                # check if we've been below the threshold for longer than the gap
                if (ms - last_below_threshold_time) >= config.vo_gap_ms:
                    # mark the dip-out time as the last moment we went below the threshold
                    timestamps_ms.append(last_below_threshold_time)
                    last_below_threshold_time = None
                    dip_active = False

    return timestamps_ms

def get_full_audio_mix(
    vo: List[RenderTrack], 
    ov: List[RenderTrack] | AudioSegment, 
    config: RenderAudioConfig
) -> AudioSegment:
    """
    Creates full mixed audio of dialog (vo) and MnE (ov) making sure MnE audio is dipped in volume when dialog is active.
    - vo (List[RenderTrack]): List of dialog audio tracks.
    - ov (List[RenderTrack] | AudioSegment): List of background audio tracks or single audio.
    """

    logger.info("Creates full mixed audio of dialog and MnE track...")

    if len(vo) == 0:
        error_msg = "No dialog VO audio tracks provided!"
        logger.error(error_msg)
        raise ValueError(error_msg)
    if isinstance(ov, list) and len(ov) == 0:
        error_msg = "No background OV audio tracks provided!"
        logger.error(error_msg)
        raise ValueError(error_msg)
    if isinstance(ov, AudioSegment) and ov.duration_seconds == 0:
        error_msg = "Background OV audio is empty!"
        logger.error(error_msg)
        raise ValueError(error_msg)

    # mix dialog audio tracks
    longest_vo = max(vo, key=lambda t: t.duration_ms)
    vo_dialog_audio: AudioSegment = AudioSegment.silent(
        duration=longest_vo.duration_ms,
        frame_rate=longest_vo.audio.frame_rate,
    )

    for item in vo:
        logger.info(f"Mixing dialog audio track {item.track.name} with num channels = {item.audio.channels}")
        if item.audio.channels != 2:
            logger.info(f"Converting dialog audio track {item.track.name} to stereo")
            item.audio = convert_to_stereo(item.audio)
        vo_dialog_audio = vo_dialog_audio.overlay(item.audio)
    logger.info(f"VO dialog audio created, duration = {len(vo_dialog_audio)}")

    # mix background MnE audio tracks
    if isinstance(ov, list) and all(isinstance(item, RenderTrack) for item in ov):
        longest_ov = max(ov, key=lambda t: t.duration_ms)
        ov_mne_audio: AudioSegment = AudioSegment.silent(
            duration=longest_ov.duration_ms,
            frame_rate=longest_ov.audio.frame_rate,
        )

        for item in ov:
            logger.info(f"Mixing ov audio track {item.track.name} with num channels = {item.audio.channels}")
            if item.audio.channels != 2:
                logger.info(f"Converting ov audio track {item.track.name} to stereo")
                item.audio = convert_to_stereo(item.audio)
            ov_mne_audio = ov_mne_audio.overlay(item.audio)
        logger.info(f"OV background audio created, duration = {len(ov_mne_audio)}")
    else:
        ov_mne_audio = ov
        logger.info(f"OV audio duration = {len(ov_mne_audio)}")

    #
    # mix dialog and MnE audio
    #

    # check if OV dip is enabled but config is missing
    if config.ov_dip_enable:
        logger.info("Applying OV dips with smooth transitions...")
        ov_dips_ms = get_ov_dip_timestamps(vo_dialog_audio, config.ov_dip_config)
        dip_db = config.ov_dip_config.dip_db # how much to dip OV audio in gain
        dip_in_ms = config.ov_dip_config.dip_in_ms   # how long it takes to dip in
        dip_out_ms = config.ov_dip_config.dip_out_ms # how long it takes to dip out

        ov_mne_audio = apply_ov_dips_v2(
            audio=ov_mne_audio,
            dips_ms=ov_dips_ms,
            dip_db=dip_db,
            dip_in_ms=dip_in_ms,
            dip_out_ms=dip_out_ms
        )

    logger.info(f"Full mix finished: vo dialog = {len(vo_dialog_audio)} ms, ov mne = {len(ov_mne_audio)} ms")
    
    mixed_audio = ov_mne_audio.overlay(vo_dialog_audio)
    return mixed_audio

def apply_ov_dips_v1(
    audio: AudioSegment, 
    dips_ms: List[int], 
    dip_db: int, 
    dip_in_ms: int, 
    dip_out_ms: int
) -> AudioSegment:
    """
    Apply volume dips to an audio segment at specified timestamps.
    This version is only using AudioSegment.fade methods which are
    not the most performant but are the simplest to implement.
    
    Args:
        audio: The AudioSegment to modify
        dips_ms: List of timestamps in ms where dips start and end
        dip_db: How much to dip audio in gain (negative value)
        dip_in_ms: How long it takes to dip in (ms)
        dip_out_ms: How long it takes to dip out (ms)
        
    Returns:
        Modified AudioSegment with dips applied
    """
    from tqdm import tqdm
    
    modified_audio = audio
    
    with tqdm(total=len(dips_ms) // 2, desc="Applying OV dips", unit="dip") as dip_pbar:
        for i in range(0, len(dips_ms), 2):
            dip_in_start = dips_ms[i]
            dip_out_start = dips_ms[i + 1] if i + 1 < len(dips_ms) else len(modified_audio)
            
            modified_audio = modified_audio.fade(
                from_gain=0, 
                to_gain=dip_db, 
                start=dip_in_start, 
                duration=dip_in_ms
            )
            modified_audio = modified_audio.fade(
                from_gain=0, 
                to_gain=-dip_db, 
                start=dip_out_start, 
                duration=dip_out_ms
            )
            dip_pbar.update(1)
    
    return modified_audio

def apply_ov_dips_v2(
    audio: AudioSegment, 
    dips_ms: List[int], 
    dip_db: int, 
    dip_in_ms: int, 
    dip_out_ms: int
) -> AudioSegment:
    """
    Apply volume dips to an audio segment at specified timestamps using vectorized operations.
    This is an optimized version that uses NumPy's vectorized operations for better performance.
    
    Args:
        audio: The AudioSegment to modify
        dips_ms: List of timestamps in ms where dips start and end
        dip_db: How much to dip audio in gain (negative value)
        dip_in_ms: How long it takes to dip in (ms)
        dip_out_ms: How long it takes to dip out (ms)
        
    Returns:
        Modified AudioSegment with dips applied
    """
    from tqdm import tqdm
    import numpy as np
    
    # extract samples from the audio segment
    samples = np.array(audio.get_array_of_samples())
    sample_width = audio.sample_width
    channels = audio.channels
    
    samples_per_ms = audio.frame_rate / 1000
    
    # create a gain envelope array (all ones = no change)
    gain_envelope = np.ones(len(samples), dtype=np.float32)
    # convert dip_db to amplitude factor
    dip_factor = 10 ** (dip_db / 20)
    
    #
    # calculate all dip points up-front
    #
    dip_points = []
    for i in range(0, len(dips_ms), 2):
        dip_in_start = dips_ms[i]
        dip_out_start = dips_ms[i + 1] if i + 1 < len(dips_ms) else len(audio)
        
        # convert time in ms to sample indices
        dip_in_start_sample = int(dip_in_start * samples_per_ms) * channels
        dip_out_start_sample = int(dip_out_start * samples_per_ms) * channels
        dip_in_end_sample = dip_in_start_sample + int(dip_in_ms * samples_per_ms) * channels
        dip_out_end_sample = dip_out_start_sample + int(dip_out_ms * samples_per_ms) * channels
        
        # make sure we don't go out of bounds
        if dip_in_start_sample >= len(samples):
            continue
            
        dip_points.append((dip_in_start_sample, dip_in_end_sample, dip_out_start_sample, dip_out_end_sample))
    
    #
    # process all dips in a single vectorized pass
    #
    with tqdm(total=len(dip_points), desc="Applying OV dips", unit="dip") as dip_pbar:
        for dip_in_start_sample, dip_in_end_sample, dip_out_start_sample, dip_out_end_sample in dip_points:
            # make sure endpoints are within bounds
            dip_in_end_sample = min(dip_in_end_sample, len(gain_envelope))
            dip_out_start_sample = min(dip_out_start_sample, len(gain_envelope))
            dip_out_end_sample = min(dip_out_end_sample, len(gain_envelope))
            
            # vectorized fade in (from 1.0 to dip_factor)
            if dip_in_end_sample > dip_in_start_sample:
                fade_in_length = dip_in_end_sample - dip_in_start_sample
                fade_in_factors = 1.0 - (1.0 - dip_factor) * np.linspace(0, 1, fade_in_length, endpoint=False)
                gain_envelope[dip_in_start_sample:dip_in_end_sample] = np.minimum(
                    gain_envelope[dip_in_start_sample:dip_in_end_sample],
                    fade_in_factors
                )
            
            # vectorized full dip section
            if dip_out_start_sample > dip_in_end_sample:
                gain_envelope[dip_in_end_sample:dip_out_start_sample] = np.minimum(
                    gain_envelope[dip_in_end_sample:dip_out_start_sample],
                    dip_factor
                )
            
            # vectorized fade out (from dip_factor to 1.0)
            if dip_out_end_sample > dip_out_start_sample:
                fade_out_length = dip_out_end_sample - dip_out_start_sample
                fade_out_factors = dip_factor + (1.0 - dip_factor) * np.linspace(0, 1, fade_out_length, endpoint=False)
                gain_envelope[dip_out_start_sample:dip_out_end_sample] = np.minimum(
                    gain_envelope[dip_out_start_sample:dip_out_end_sample],
                    fade_out_factors
                )
            
            dip_pbar.update(1)
    
    # apply the gain envelope to the samples all at once
    samples = (samples.astype(np.float32) * gain_envelope).astype(samples.dtype)
    
    modified_data = samples.tobytes()
    return audio._spawn(modified_data)
