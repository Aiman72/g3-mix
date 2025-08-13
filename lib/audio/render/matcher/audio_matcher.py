import numpy as np
import soundfile as sf
from scipy import signal
import time
from typing import Optional, Dict, Any, List, TypedDict
from pathlib import Path
from lib.audio.render.matcher.config import MatcherConfig, MatcherDefaults
from lib.audio.render.matcher.utils import BitDepthInfo
from lib.audio.render.track import RenderTrack
from lib.models.track.base import Track, TrackRole
from tqdm import tqdm
from lib.audio.render.matcher.utils import resample_audio

from lib.app_logger import get_logger
logger = get_logger(__name__)

ENABLE_DEBUG_LOGGING = False

class ReferenceCharacteristics(TypedDict, total=False):
    channels: int
    rms: float
    loudness: float
    energy_envelope: np.ndarray
    envelope_std: float
    envelope_mean: float
    dynamic_range: float
    band_energies: List[float]

class MatchingStats(TypedDict):
    total_segments: int
    processed_segments: int
    skipped_segments: int
    failed_segments: int
    processing_time_seconds: float

class ConsolidationStats(TypedDict):
    total_segments: int
    processed_segments: int
    skipped_segments: int
    peak_level: float
    peak_level_db: float
    duration_seconds: float
    sample_rate: int
    channels: int
    processing_time_seconds: float

class AudioMatcher:
    """
    Acoustic matcher that analyzes reference audio characteristics
    and applies them to dubbed audio segments.
    
    Supports multiple bit depths and sample rates.
    """
    def __init__(self, 
        reference_audio: np.ndarray, 
        reference_sample_rate: int, 
        reference_bit_depth: int,
        matcher_config: MatcherConfig
    ):
        """
        Initialize with complete reference audio track.
        
        Args:
            reference_audio: Full reference audio array (can be stereo or mono)
            reference_sr: Reference sample rate in Hz
            reference_bit_depth: Bit depth of reference (16, 24, 32, etc.)
            matcher_config: Audio Matcher configuration
        """
        self.reference_audio = reference_audio
        self.reference_sr = reference_sample_rate
        self.reference_bd = reference_bit_depth

        self.reference_characteristics: ReferenceCharacteristics = {}
        
        # if reference_bit_depth:
        #     self.reference_bd = reference_bit_depth
        # else:
        #     self.reference_bd = self._detect_bit_depth(reference_audio)
        
        # Convert to mono for analysis if stereo
        if len(reference_audio.shape) == 2:
            self.reference_mono = np.mean(reference_audio, axis=1)
        else:
            self.reference_mono = reference_audio
        
        # Frequency bands optimized for dialogue
        self.freq_bands = [
            (50, 200),      # Bass/chest voice
            (200, 500),     # Low mids/warmth
            (500, 1500),    # Mids/main dialogue presence
            (1500, 4000),   # High mids/clarity
            (4000, 8000),   # Highs/air
            (8000, 16000)   # Super highs/room tone
        ]
        
        # Configuration
        self.max_boost_db = 18.0  # Maximum EQ boost
        self.compression_threshold = 0.5
        self.min_segment_samples = 100  # Minimum segment length to process
        
        logger.info(f"☑️ AudioMatcher initialized: {len(reference_audio)/reference_sample_rate:.2f}s at {reference_sample_rate}Hz/{self.reference_bd}bit")
    
    def _detect_bit_depth(self, audio: np.ndarray) -> int:
        """
        Detect bit depth from audio array dtype and value range.
        
        Args:
            audio: Audio array
            
        Returns:
            Detected bit depth (16, 24, or 32)
        """
        # Check dtype
        if audio.dtype == np.int16:
            return 16
        elif audio.dtype == np.int32:
            return 32
        elif audio.dtype in [np.float32, np.float64]:
            # For float audio, check the range to infer original bit depth
            max_val = np.max(np.abs(audio))
            if max_val <= 1.0:
                # Normalized float, assume 24-bit as default for professional audio
                return 24
            elif max_val <= 32768:
                return 16
            elif max_val <= 8388608:
                return 24
            else:
                return 32
        else:
            # Default to 24-bit for unknown
            logger.warning(f"Unknown audio dtype {audio.dtype}, assuming 24-bit")
            return 24
    
    def get_bit_depth_info(self) -> Dict[str, Any]:
        """
        Get bit depth information for reporting.
        
        Returns:
            Dictionary with bit depth details
        """
        return {
            'bit_depth': self.reference_bd,
            'dynamic_range_db': self.reference_bd * 6.02,  # Theoretical dynamic range
            'noise_floor_db': -(self.reference_bd * 6.02 + 1.76)  # Theoretical noise floor
        }
    
    def analyze_processed_reference(
        self, 
        in_ms: float, 
        out_ms: float
    ) -> ReferenceCharacteristics:
        """
        Checks the reference audio and figures out what makes it sound like it does
        basically what we're trying to copy/match
        """
        try:
            # convert milliseconds to sample indices
            start_sample = int(in_ms * self.reference_sr / 1000)
            end_sample = int(out_ms * self.reference_sr / 1000)

            # extract range from reference audio
            audio = self.reference_audio[start_sample:end_sample]

            # Calculate time in seconds and percentage of reference audio
            n_samples = self.reference_audio.shape[0] if self.reference_audio.ndim == 1 else self.reference_audio.shape[0]
            start_sample = max(0, int(in_ms * self.reference_sr / 1000))
            end_sample = min(n_samples, int(out_ms * self.reference_sr / 1000))
            if end_sample <= start_sample:
                raise ValueError(f"❌ Empty/invalid reference range: {in_ms:.1f}ms–{out_ms:.1f}ms")
            if ENABLE_DEBUG_LOGGING:
                start_sec = start_sample / self.reference_sr
                end_sec = end_sample / self.reference_sr
                percentage = (end_sample - start_sample) / n_samples * 100
                logger.info(f"- Analyzing reference: {start_sec:.2f}s - {end_sec:.2f}s ({percentage:.1f}%)")
            
            # gotta make it mono for analysis
            if len(audio.shape) == 2:
                working_audio = np.mean(audio, axis=1)  # avg the channels
            else:
                working_audio = audio

            # TODO: shall we add this check if slice is too short?
            # if working_audio.size < max(1, int(0.02 * self.reference_sr)):
            #     raise ValueError("❌ Reference slice too short for robust analysis")
            
            # remember if its stereo or mono for later
            self.reference_characteristics['channels'] = 1 if len(audio.shape) == 1 else 2
            
            # calculate basic RMS level
            rms = np.sqrt(np.mean(working_audio**2))
            self.reference_characteristics['rms'] = rms
            
            # calculate perceptual loudness (frequency weighted)
            try:
                # normalize the audio to prevent overflow
                normalized_audio = working_audio / (np.max(np.abs(working_audio)) + 1e-10)
                
                # Use a simple frequency weighting approach
                # emphasis on  1-5kHz 
                nyquist = self.reference_sr / 2
                
                # Create simplified frequency bands for weighting approximation
                mids_band = (1000, 5000)  # where human hearing is most sensitive
                low = mids_band[0] / nyquist
                high = min(mids_band[1], nyquist * 0.95) / nyquist
                
                # Create and apply a gentle bandpass to emphasize speech frequencies
                # b, a = signal.butter(2, [low, high], btype='band')
                # weighted_audio = signal.filtfilt(b, a, normalized_audio)

                # 2nd-order sections are numerically more stable than (b, a) with filtfilt
                # especially for narrow bands/long signals
                sos = signal.butter(2, [low, high], btype='band', output='sos')
                weighted_audio = signal.sosfiltfilt(sos, normalized_audio)
                
                # Calculate perceived loudness safely
                loudness = np.sqrt(np.mean(weighted_audio**2))
                # Scale it back up to proper level (accounting for normalization)
                loudness = loudness * np.max(np.abs(working_audio))
                
                self.reference_characteristics['loudness'] = loudness
                
            except Exception as e:
                # Fallback to RMS if there's an issue with weighting
                self.reference_characteristics['loudness'] = rms
            
            # looking at how energy changes thru time
            frame_size = int(0.05 * self.reference_sr)  # 50ms frames
            hop_length = frame_size // 2
            
            frames = []
            for i in range(0, len(working_audio) - frame_size, hop_length):
                frame = working_audio[i:i + frame_size]
                frame_energy = np.sum(frame**2)
                frames.append(frame_energy)
            
            energy_envelope = np.array(frames)
            self.reference_characteristics['energy_envelope'] = energy_envelope
            
            # smooth it out a bit to get overall shape
            window_size = min(15, len(energy_envelope) // 4)  # Smooth over multiple frames
            if window_size > 0:
                kernel = np.ones(window_size) / window_size
                smoothed_envelope = np.convolve(energy_envelope, kernel, mode='valid')
                
                # just grab some general stats on the dynamics
                if len(smoothed_envelope) > 1:
                    # basic stats are good enough - mean and std deviation
                    self.reference_characteristics['envelope_std'] = np.std(smoothed_envelope)
                    self.reference_characteristics['envelope_mean'] = np.mean(smoothed_envelope)
            
            # Get overall dynamic range
            if len(energy_envelope) > 0:
                non_zero_energies = energy_envelope[energy_envelope > 0]
                if len(non_zero_energies) > 0:
                    # Get dynamic range in a more reliable way by looking at percentiles
                    # instead of absolute min/max which could be affected by outliers
                    p99 = np.percentile(non_zero_energies, 99)
                    p10 = np.percentile(non_zero_energies, 10)
                    if p10 > 0:  # avoid division by zero
                        dynamic_range = np.log10(p99 / p10)
                        self.reference_characteristics['dynamic_range'] = dynamic_range
            
            # check whats going on in each freq band
            band_energies = []
            for low_freq, high_freq in self.freq_bands:
                nyquist = self.reference_sr / 2
                low = low_freq / nyquist  # normalize freqs
                high = min(high_freq, nyquist * 0.95) / nyquist  # stay away from nyquist
                
                # bandpass each range
                b, a = signal.butter(2, [low, high], btype='band')  # order=2 is fine
                filtered = signal.filtfilt(b, a, working_audio)  # zero phase filtering
                
                # how much energy in this band?
                energy = np.sqrt(np.mean(filtered**2))
                band_energies.append(energy)
            
            self.reference_characteristics['band_energies'] = band_energies
            return self.reference_characteristics
            
        except Exception as e:
            logger.error(f"❌ Error analyzing reference audio: {str(e)}")
            raise
    
    def process_dry_audio(
        self, 
        dry_audio: np.ndarray,
        start_ms: float,
        end_ms: float,
        output_path: str,
        target_bit_depth: Optional[int] = None
    ) -> bool:
        """
        Process a segment of dubbed audio to match reference characteristics.
        Args:
            dry_audio: Full dubbed audio track array
            start_ms: Segment start time in milliseconds
            end_ms: Segment end time in milliseconds
            output_path: Path to save the processed segment
            target_bit_depth: Target bit depth for output (defaults to reference bit depth)
        Returns:
            True if successful, False otherwise
        """
        try:
            if not self.reference_characteristics:
                raise ValueError("No reference analyzed. Call analyze_processed_reference first.")
            
            # Use reference bit depth if not specified
            if target_bit_depth is None:
                target_bit_depth = self.reference_bd
            
            # Convert ms to samples
            start_sample = int(start_ms * self.reference_sr / 1000)
            end_sample = int(end_ms * self.reference_sr / 1000)
            
            # Bounds checking
            start_sample = max(0, start_sample)
            end_sample = min(len(dry_audio) if len(dry_audio.shape) == 1 else len(dry_audio[:, 0]), end_sample)
            
            if start_sample >= end_sample:
                logger.error(f"❌ Invalid dry audio segment: {start_ms:.1f}ms - {end_ms:.1f}ms")
                return False
            
            # Extract segment
            if len(dry_audio.shape) == 2:
                segment_audio = dry_audio[start_sample:end_sample]
                working_audio = np.mean(segment_audio, axis=1)  # Convert to mono for processing
            else:
                segment_audio = dry_audio[start_sample:end_sample]
                working_audio = segment_audio.copy()
            
            if len(working_audio) < self.min_segment_samples:
                logger.warning(f"Segment too short to process ({len(working_audio)} samples), saving as-is")
                sf.write(output_path, segment_audio, self.reference_sr, subtype=self._get_subtype_for_bit_depth(target_bit_depth))
                return True
            
            # Apply acoustic matching pipeline
            processed_audio = working_audio.copy()
            
            # Step 1: EQ matching
            processed_audio = self._apply_eq_matching(processed_audio)
            # Step 2: Loudness matching
            processed_audio = self._apply_loudness_matching(processed_audio)
            # Step 3: Dynamics matching (optional)
            if 'dynamic_range' in self.reference_characteristics:
                processed_audio = self._apply_dynamics_matching(processed_audio)
            # Step 4: Apply dithering if reducing bit depth
            if target_bit_depth < self.reference_bd:
                processed_audio = self._apply_dither(processed_audio, target_bit_depth)
            # Step 5: Prevent clipping with soft limiting
            max_amplitude = np.max(np.abs(processed_audio))
            if max_amplitude > 1.0:
                logger.debug(f"Applying soft limiting: peak {max_amplitude:.3f}")
                # Soft limiting using tanh
                processed_audio = np.tanh(processed_audio * 0.9) / np.tanh(0.9)
            elif max_amplitude > 0.95:
                # Gentle limiting for peaks close to maximum
                processed_audio = processed_audio * (0.95 / max_amplitude)
            
            # Step 6: Convert back to original channel format
            if self.reference_characteristics.get('channels', 1) == 2:
                # Create stereo from mono (duplicate channels)
                processed_audio = np.stack([processed_audio, processed_audio], axis=1)
            
            # Save processed segment with appropriate bit depth
            sf.write(output_path, processed_audio, self.reference_sr, 
                    subtype=self._get_subtype_for_bit_depth(target_bit_depth))
            
            # logger.debug(f"Processed segment {start_ms:.0f}-{end_ms:.0f}ms -> {output_path} ({target_bit_depth}bit)")
            return True
            
        except Exception as e:
            logger.error(f"Error processing dry audio segment {start_ms:.0f}-{end_ms:.0f}ms: {str(e)}")
            return False
    
    def _get_subtype_for_bit_depth(self, bit_depth: int) -> str:
        """
        Get soundfile subtype string for given bit depth.
        
        Args:
            bit_depth: Target bit depth
            
        Returns:
            Subtype string for soundfile
        """
        subtypes = {
            16: 'PCM_16',
            24: 'PCM_24',
            32: 'PCM_32',
            8: 'PCM_U8'
        }
        return subtypes.get(bit_depth, 'PCM_24')  # Default to 24-bit
    
    def _apply_eq_matching(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply EQ matching based on reference band energies.
        Splits audio into frequency bands, matches band RMS to reference, and sums.
        """
        if not self.reference_characteristics.get('band_energies'):
            return audio
        
        processed = np.zeros_like(audio)
        nyquist = self.reference_sr / 2.0
        max_boost = 10 ** (self.max_boost_db / 20.0)
        
        for i, (low_freq, high_freq) in enumerate(self.freq_bands):
            # Normalize cutoff frequencies; avoid getting too close to Nyquist
            low = max(1.0, low_freq) / nyquist
            high = min(high_freq, nyquist * 0.95) / nyquist
            
            # Guard against invalid band specification
            if not (0 < low < high < 1):
                continue
            
            # Bandpass filter
            # b, a = signal.butter(2, [low, high], btype='band')
            # band_content = signal.filtfilt(b, a, audio)

            # Switch to SOS and keep the bandpass operation robust
            sos = signal.butter(2, [low, high], btype='band', output='sos')
            band_content = signal.sosfiltfilt(sos, audio)
            
            # Compute current and target energies
            current_energy = float(np.sqrt(np.mean(band_content**2)) + 1e-12)
            target_energy = float(self.reference_characteristics['band_energies'][i] + 1e-12)
            
            # Compute correction factor with sensible bounds
            correction = target_energy / current_energy
            correction = np.clip(correction, 0.1, max_boost)
            
            processed += band_content * correction
        
        return processed
    
    def _apply_loudness_matching(self, audio: np.ndarray) -> np.ndarray:
        """
        Match overall perceived loudness to reference using a simple perceptual
        weighting (bandpass around 1-5kHz). Falls back to RMS if needed.
        """
        target_loudness = float(self.reference_characteristics.get('loudness', self.reference_characteristics.get('rms', 0.1)))
        if target_loudness <= 0:
            return audio
        
        try:
            # Normalize to prevent numerical issues
            max_val = float(np.max(np.abs(audio)) + 1e-12)
            normalized = audio / max_val
            
            # Perceptual band (1-5 kHz)
            nyquist = self.reference_sr / 2.0
            mids_band = (1000.0, 5000.0)
            low = mids_band[0] / nyquist
            high = min(mids_band[1], nyquist * 0.95) / nyquist
            
            if not (0 < low < high < 1):
                raise ValueError("Invalid perceptual band")
            
            b, a = signal.butter(2, [low, high], btype='band')
            weighted = signal.filtfilt(b, a, normalized)
            
            current_loudness = float(np.sqrt(np.mean(weighted**2))) * max_val
            if current_loudness > 0:
                gain = target_loudness / current_loudness
                # TODO: we need to add here some sane gain limits to avoid explosions
                # gain = float(np.clip(gain, 0.1, 10.0))
                return audio * gain
            
        except Exception:
            # Fallback to RMS-based gain
            pass
        
        current_rms = float(np.sqrt(np.mean(audio**2)) + 1e-12)
        gain = target_loudness / current_rms if current_rms > 0 else 1.0
        # TODO: we need to add here some sane gain limits to avoid explosions
        # gain = float(np.clip(gain, 0.1, 10.0))
        return audio * gain
    
    def _apply_dynamics_matching(self, audio: np.ndarray) -> np.ndarray:
        """
        Optionally compress dynamics to approximate reference dynamic range,
        using a simple sample-wise soft compressor above a fixed threshold.
        Also re-applies loudness matching afterward.
        """
        ref_dynamic_range = self.reference_characteristics.get('dynamic_range')
        if ref_dynamic_range is None:
            return audio
        
        try:
            # Frame-based energy analysis
            frame_size = max(1, int(0.05 * self.reference_sr))  # 50ms
            hop = max(1, frame_size // 2)
            if len(audio) < frame_size:
                return audio
            
            frames = [audio[i:i+frame_size] for i in range(0, len(audio) - frame_size, hop)]
            if not frames:
                return audio
            
            energies = np.array([np.sum(f**2) for f in frames])
            non_zero = energies[energies > 0]
            if len(non_zero) == 0:
                return audio
            
            p99 = float(np.percentile(non_zero, 99))
            p10 = float(np.percentile(non_zero, 10))
            if p10 <= 0:
                return audio
            current_dr = np.log10(p99 / p10)
            
            processed = audio.copy()
            if current_dr > ref_dynamic_range:
                ratio = ref_dynamic_range / current_dr if current_dr > 0 else 1.0
                threshold = self.compression_threshold
                for i in range(len(processed)):
                    x = processed[i]
                    ax = abs(x)
                    if ax > threshold:
                        over = ax - threshold
                        compressed = threshold + over * ratio
                        processed[i] = np.sign(x) * compressed
            else:
                processed = audio
            
            # Re-match loudness after compression
            processed = self._apply_loudness_matching(processed)
            return processed
        except Exception:
            # If anything goes wrong, return original audio
            return audio
    
    def _apply_dither(self, audio: np.ndarray, target_bit_depth: int) -> np.ndarray:
        """
        Apply triangular dithering when reducing bit depth.
        
        Args:
            audio: Audio to dither
            target_bit_depth: Target bit depth
            
        Returns:
            Dithered audio
        """
        if target_bit_depth >= self.reference_bd:
            return audio
        
        # Calculate dither amplitude (1 LSB of target bit depth)
        dither_amplitude = 1.0 / (2 ** (target_bit_depth - 1))
        
        # Generate triangular dither
        dither = np.random.triangular(-dither_amplitude, 0, dither_amplitude, len(audio))
        
        # Apply dither
        dithered = audio + dither
        
        logger.debug(f"Applied dithering for {self.reference_bd}→{target_bit_depth} bit conversion")
        return dithered

def match_speaker_segments(
    tracks: List[RenderTrack], 
    reference_track_role: TrackRole,
    bit_depth_info: BitDepthInfo,
    output_dir: Path,
    matcher_config: MatcherConfig
) -> MatchingStats:
    """
    Process all dialogue segments in a given list of tracks by matching
    loudness, dynamics, and spectral characteristics to a reference track.
    Args:
        tracks: List of RenderTrack objects
        reference_track_role: Role of reference track
        bit_depth_info: Bit depth information for all tracks
        output_dir: Path to output directory for matched segments
        matcher_config: Audio Matcher configuration
    """

    try:
        reference_track: RenderTrack = next(t for t in tracks if t.track.role == reference_track_role)
        reference_bd: int = bit_depth_info['bit_depths'].get(reference_track.track.name, MatcherDefaults.DEFAULT_BIT_DEPTH)
        logger.info(f"- Reference track: {reference_track.track.name}, duration: {reference_track.duration_ms}")
        logger.info(f"- Reference track bit depth: {reference_bd}bit")
    except StopIteration:
        raise ValueError("❌ No reference track found!")

    if not Path(reference_track.audio).exists():
        raise ValueError(f"❌ Reference track audio file not found: {reference_track.audio}")

    reference_audio, reference_sr = sf.read(reference_track.audio)
    matcher = AudioMatcher(
        reference_audio, 
        reference_sr, 
        reference_bd,
        matcher_config
    )
    
    # Track progress
    total_segments = 0
    processed = 0
    skipped = 0
    failed = []
    start_time = time.time()
    
    # Count speaker segments only
    for track_with_audio in tracks:
        track: Track = track_with_audio.track
        if track.speaker_id:  # Only speaker tracks (dialogue)
            total_segments += len(track.segments)
    
    logger.info(f"▶️ Found {total_segments} dialogue segments to process...")

    # Matched dialog audio files
    output_dir.mkdir(exist_ok=True)

    # Initialize progress bar for segment processing
    pbar = tqdm(total=total_segments, desc="Audio matching segments", unit="segment")

    for track_with_audio in tracks:
        track: Track = track_with_audio.track

        # Skip non-dialogue tracks
        if not track.speaker_id:
            continue

        if not Path(track_with_audio.audio).exists():
            logger.warning(f"⚠️ Skipping {track.name} - dubbed file not found")
            skipped += 1
            continue

        track_audio, track_sr = sf.read(track_with_audio.audio)

        # gotta fix samplerate if they dont match
        if track_sr != reference_sr:
            track_audio = resample_audio(track_audio, track_sr, reference_sr)

        # process track segments
        for segment in track.segments:
            output_filepath = output_dir / f"{segment.id}_matched.wav"

            try:
                matcher.analyze_processed_reference(
                    segment.in_ms, 
                    segment.out_ms
                )
                success = matcher.process_dry_audio(
                    track_audio, 
                    segment.in_ms, 
                    segment.out_ms, 
                    str(output_filepath),
                    bit_depth_info['target_bit_depth']
                )

                if success:
                    processed += 1
                else:
                    failed.append({
                        'track': track.name,
                        'filename': str(output_filepath),
                        'error': 'processing returned False'
                    })
                pbar.update(1)
            except Exception as e:
                logger.error(f"❌ Error while processing {track.name}/{segment.id}: {str(e)}")
                failed.append({
                    'track': track.name,
                    'filename': str(output_filepath),
                    'error': str(e)
                })
                pbar.update(1)

    pbar.close()

    if failed:
        logger.error(f"\n⚠️ Failed segments ({len(failed)}):")
        for seg in failed:
            print(f"  - {seg['track']}/{seg['filename']}")
    logger.warning(f"⏭️ Skipped audio matching for {skipped} segments")
    logger.info(f"✅ Successfully processed audio matching for {processed} segments\n\n")

    processing_time_seconds = time.time() - start_time
    return MatchingStats(
        total_segments=total_segments,
        processed_segments=processed,
        skipped_segments=skipped,
        failed_segments=len(failed),
        processing_time_seconds=processing_time_seconds,
    )

def consolidate_matched_segments(
    tracks: List[RenderTrack], 
    segments_dir: Path, 
    sample_rate: int,
    export_dir: Path
) -> tuple[str, ConsolidationStats]:
    """
    Consolidate all matched audio segments into a single mono master file.
    
    Args:
        tracks: List of rendered tracks containing segments
        segments_dir: Directory containing matched segment files
        sample_rate: Target sample rate for output
        export_dir: Directory for output
    
    Returns:
        Path to the consolidated master file
    """
    logger.info("- Starting audio consolidation")
    start_time = time.time()
    
    # Calculate total duration needed
    max_end_time_ms = 0
    total_segments = 0
    
    for track_render in tracks:
        track: Track = track_render.track
        if not track.speaker_id:  # Skip non-speaker tracks
            continue
            
        for segment in track.segments:
            end_time_ms = segment.out_ms
            max_end_time_ms = max(max_end_time_ms, end_time_ms)
            total_segments += 1
    
    # Add 1 second padding
    total_duration_seconds = (max_end_time_ms / 1000.0) + 1.0
    total_samples = int(total_duration_seconds * sample_rate)
    
    logger.info(f"- Creating mono buffer: {total_duration_seconds:.2f}s ({total_samples} samples) at {sample_rate}Hz")
    logger.info(f"- Processing {total_segments} segments")
    
    # Create mono output buffer
    output_buffer = np.zeros(total_samples, dtype=np.float32)
    
    # Process each segment
    processed = 0
    skipped = 0
    
    # Initialize progress bar for consolidation
    pbar = tqdm(total=total_segments, desc="Consolidating segments", unit="segment")
    
    for track_render in tracks:
        track: Track = track_render.track
        if not track.speaker_id:  # Skip non-speaker tracks
            continue
            
        for segment in track.segments:
            segment_file = segments_dir / f"{segment.id}_matched.wav"
            
            if not segment_file.exists():
                logger.warning(f"⚠️ Segment file not found: {segment_file}")
                skipped += 1
                pbar.update(1)
                continue
            
            try:
                # Load segment audio
                segment_audio, segment_sr = sf.read(str(segment_file))
                
                # Convert to mono if stereo (average channels)
                if len(segment_audio.shape) == 2:
                    segment_audio = np.mean(segment_audio, axis=1)
                
                # Resample if needed
                if segment_sr != sample_rate:
                    segment_audio = resample_audio(segment_audio, segment_sr, sample_rate)
                    segment_sr = sample_rate
                
                # Calculate position in output buffer
                start_sample = int(segment.in_ms * sample_rate / 1000)
                end_sample = start_sample + len(segment_audio)
                
                # Ensure we don't exceed buffer bounds
                if end_sample > total_samples:
                    segment_audio = segment_audio[:total_samples - start_sample]
                    end_sample = total_samples
                
                # Add to output buffer (simple mixing - sum overlapping samples)
                output_buffer[start_sample:end_sample] += segment_audio
                
                processed += 1
                pbar.update(1)
                # logger.debug(f"- Added segment {segment.id} at {segment.in_ms}ms-{segment.out_ms}ms")
                
            except Exception as e:
                logger.error(f"❌ Error processing segment {segment.id}: {e}")
                skipped += 1
                pbar.update(1)
    
    pbar.close()
    
    # Check peak level but preserve matched levels (no normalization)
    max_level = np.max(np.abs(output_buffer))
    logger.info(f"- Peak level: {max_level:.3f} ({20*np.log10(max_level + 1e-10):.1f} dB)")
    
    if max_level > 1.0:
        logger.warning(f"⚠️ Output is clipping! Peak is {20*np.log10(max_level):.1f} dB over 0dBFS")
        logger.warning("Consider reducing levels in the acoustic matching stage...")
    
    # Save consolidated mono output
    export_dir.mkdir(parents=True, exist_ok=True)
    output_path = export_dir / "dialog.wav"
    sf.write(str(output_path), output_buffer, sample_rate)
    
    logger.info(f"💾 Saved consolidated mono mix: {output_path}")
    logger.info(f"Duration: {total_duration_seconds:.2f}s, Sample rate: {sample_rate}Hz, Channels: 1 (Mono)")

    logger.info(f"✅ Consolidation complete: {processed} segments processed, {skipped} skipped\n\n")

    processing_time_seconds = time.time() - start_time
    stats: ConsolidationStats = {
        'total_segments': total_segments,
        'processed_segments': processed,
        'skipped_segments': skipped,
        'peak_level': float(max_level),
        'peak_level_db': float(20*np.log10(max_level + 1e-10)),
        'duration_seconds': float(total_duration_seconds),
        'sample_rate': int(sample_rate),
        'channels': 1,
        'processing_time_seconds': float(processing_time_seconds),
    }
    return str(output_path), stats