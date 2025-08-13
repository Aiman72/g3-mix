from pydub import AudioSegment
from pathlib import Path
import os

def export_wav(audio: AudioSegment, output: Path, 
                sample_rate: int, bit_depth: int, num_channels: int = 1):
    """ Export audio segment to WAV file with given sample rate and bit depth. 
        Default bit depth is 16-bit and default number of channels is 1 (mono)."""
    
    codec: str = {
        16: "pcm_s16le",
        24: "pcm_s24le",
        32: "pcm_s32le"
    }.get(bit_depth, "pcm_s16le")

    audio = audio.set_channels(num_channels)

    os.makedirs(os.path.dirname(output), exist_ok=True)
    audio.export(out_f=output, format="wav", 
                 parameters=["-ar", str(sample_rate), "-acodec", codec])

def convert_to_stereo(audio_segment: AudioSegment) -> AudioSegment:
    """
    Convert any audio format to stereo (2 channels)
    Works with any number of channels, including 5.1
    """
    # if already stereo, return as is
    if audio_segment.channels == 2:
        return audio_segment
    
    # if mono, simply convert to stereo
    if audio_segment.channels == 1:
        return audio_segment.set_channels(2)
    
    # if 5.1, mix down to stereo
    if audio_segment.channels == 6:
        return convert_51_to_stereo(audio_segment)

    # for multi-channel audio we need to first convert to mono
    # then to stereo to avoid pydub's channel conversion limitation
    mono_audio = audio_segment.set_channels(1)
    return mono_audio.set_channels(2)

def convert_51_to_stereo(audio_segment: AudioSegment) -> AudioSegment:
    """
    Convert 5.1 channel audio to stereo with proper channel mixing
    """
    assert audio_segment.channels == 6, f"Audio segment has {audio_segment.channels} channels, expected 6"
    
    # split into mono channels
    channels = audio_segment.split_to_mono()
    
    # 5.1 channels are: Front Left, Front Right, Center, LFE, Surround Left, Surround Right
    fl, fr, c, lfe, sl, sr = channels
    
    # mix down to stereo (standard downmix coefficients)
    # left = fl + 0.707*c + 0.707*sl + 0.5*lfe
    # right = fr + 0.707*c + 0.707*sr + 0.5*lfe
    left = fl.overlay(c - 3)  # -3dB ~= 0.707 amplitude
    left = left.overlay(sl - 3)
    left = left.overlay(lfe - 6)  # -6dB ~= 0.5 amplitude
    
    right = fr.overlay(c - 3)
    right = right.overlay(sr - 3)
    right = right.overlay(lfe - 6)
    
    # combine left and right into a stereo track
    stereo = AudioSegment.from_mono_audiosegments(left, right)
    
    return stereo