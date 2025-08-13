from lib.audio.render.config import RenderAudioConfig
from lib.audio.render.utils import export_audio_to_wav
from lib.models.track.base import Track
from lib.sonic.sonic import sonic_stretch_audio
from pydub import AudioSegment
from tqdm import tqdm
from typing import Optional, Union
from lib.audio.utils.audio_cache import AudioCache
import os

from lib.app_logger import get_logger
logger = get_logger(__name__)

AUDIO_CACHE_MAX_SIZE_MB = 500

class RenderTrack:
    def __init__(self, track: Track, audio: Union[AudioSegment, str], duration_ms: int):
        self.track = track
        self.audio = audio
        self.duration_ms = duration_ms

def render_track(
    track: Track, 
    config: RenderAudioConfig, 
    load_audio: bool = True,
    export_dir: Optional[str] = None
) -> RenderTrack:
    """
    Creates rendered track that contains track meta-data and track audio
    Args:
        track: Track to render
        config: Audio rendering configuration
        load_audio: 
            Load audio from disk into RenderTrack object, 
            otherwise sets the path to the track audio file
        export_dir: 
            Directory to export rendered track audio to (if load_audio is False)
    """
    if track.is_empty:
        logger.error(f"Track {track.name} has no segments to render!")
        raise ValueError(f"Track {track.name} has no segments to render!")
    
    logger.info(f"Rendering track {track.name} with {len(track.segments)} segments...")
    logger.info(f"Segment fades will {'NOT ' if not config.vo_fade_enable else ''}be applied")

    # create audio cache (to avoid loading the same files multiple times)
    audio_cache = AudioCache(max_size_mb=AUDIO_CACHE_MAX_SIZE_MB)

    def silence(duration_ms: int) -> AudioSegment:
        return AudioSegment.silent(
            duration=duration_ms,
            frame_rate=config.sample_rate,
        )

    # limit fade duration to audio length to prevent length changes
    def fade_in(audio: AudioSegment) -> AudioSegment:
        attack_ms = min(config.vo_fade_config.fade_in_ms, len(audio))
        if attack_ms > 0:
            audio = audio.fade_in(attack_ms)
        return audio
    def fade_out(audio: AudioSegment) -> AudioSegment:
        release_ms = min(config.vo_fade_config.fade_out_ms, len(audio))
        if release_ms > 0:
            audio = audio.fade_out(release_ms)
        return audio

    # rendered whole track audio
    track_audio = silence(0)

    with tqdm(total=len(track.segments), desc=f"Rendering {track.name}", unit="segment") as pbar:
        for seg in track.segments:
            # add silence if there's a gap before the start of the segment
            if seg.in_ms > len(track_audio):
                track_audio = track_audio + silence(seg.in_ms - len(track_audio))
            else:
                # overlap from previous segment
                track_audio = track_audio[:seg.in_ms]

            # load segment audio from file or cache
            seg_audio: Optional[AudioSegment] = audio_cache.get(seg.media_path)
            if seg_audio is None:
                if seg.media_path.endswith(".mp3"):
                    seg_audio = AudioSegment.from_mp3(seg.media_path)
                elif seg.media_path.endswith(".wav"):
                    seg_audio = AudioSegment.from_wav(seg.media_path)
                else:
                    seg_audio = AudioSegment.from_file(seg.media_path)
                audio_cache.put(seg.media_path, seg_audio)
            
            # starting offset
            seg_offset_ms = seg.media_offset_ms

            # apply tempo (playback rate) change if needed
            if seg.media_tempo and seg.media_tempo != 1.0:
                seg_audio = sonic_stretch_audio(seg_audio, seg.media_tempo)

            # handling segment audio start offset position against segment start
            skew_ms = seg_offset_ms - seg.in_ms
            seg_offset_ms = seg.in_ms
            if skew_ms > 0:
                if config.vo_fade_enable:
                    seg_audio = fade_in(seg_audio)
                seg_audio = silence(skew_ms) + seg_audio
            else:
                seg_audio = seg_audio[abs(skew_ms):]
                if config.vo_fade_enable:
                    seg_audio = fade_in(seg_audio)

            # handling segment audio duration against segment end
            excess_ms = seg_offset_ms + len(seg_audio) - seg.out_ms
            if excess_ms > 0:
                seg_audio = seg_audio[:-excess_ms]
                if config.vo_fade_enable:
                    seg_audio = fade_out(seg_audio)
            else:
                if config.vo_fade_enable:
                    seg_audio = fade_out(seg_audio)
                seg_audio = seg_audio + silence(abs(excess_ms))

            # add segment audio
            track_audio += seg_audio

            pbar.update(1)
    
    if load_audio:
        logger.info("😶‍🌫️ Track audio loaded into memory...")
        return RenderTrack(track, track_audio, len(track_audio))

    if export_dir is None:
        raise ValueError("export_dir is required when load_audio is False")
    
    logger.info(f"📤 Exporting track audio to {export_dir}...")
    os.makedirs(export_dir, exist_ok=True)
    safe_name = os.path.basename(str(track.id))
    try:
        file_path: str = export_audio_to_wav(
            audio=track_audio,
            output_dir=export_dir,
            name=safe_name,
            config=config
        )
    except Exception as e:
        logger.exception("Failed to export audio for track %s to %s: %s", track.name, export_dir, e)
        raise

    logger.info(f"👉 Rendering track {track.name} finished!\n")
    return RenderTrack(track, file_path, len(track_audio))