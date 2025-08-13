    
import os
from collections import OrderedDict
from typing import Optional
from pydub import AudioSegment

ENABLE_PERF_LOGS = False

class AudioCache:
    """
    LRU Cache for AudioSegment objects to prevent repeatedly loading the same files
    """
    def __init__(self, max_size_mb=500):
        self.cache = OrderedDict()
        self.current_size_bytes = 0
        self.max_size_bytes = max_size_mb * 1024 * 1024  # Convert MB to bytes
        self.hits = 0
        self.misses = 0
    
    def get(self, file_path: str) -> Optional[AudioSegment]:
        if file_path in self.cache:
            # Move to end (most recently used)
            self.hits += 1
            value = self.cache.pop(file_path)
            self.cache[file_path] = value
            if ENABLE_PERF_LOGS:
                print(f">>> [cache] HIT for {os.path.basename(file_path)} (hits: {self.hits}, misses: {self.misses}, size: {self.current_size_bytes/1024/1024:.1f}MB)")
            return value
        self.misses += 1
        if ENABLE_PERF_LOGS:
            print(f">>> [cache] MISS for {os.path.basename(file_path)} (hits: {self.hits}, misses: {self.misses})")
        return None
    
    def put(self, file_path: str, audio: AudioSegment) -> None:
        # Rough estimate of audio size in bytes: length in ms * sample rate * bytes per sample * channels
        audio_size_bytes = len(audio) * 44100 * 2 * 1 / 1000  # Assuming 16-bit (2 bytes) mono audio at 44.1kHz
        
        # Check if adding this would exceed the max size, if so remove oldest entries
        if file_path in self.cache:
            # Update existing entry
            old_audio = self.cache.pop(file_path)
            old_size = len(old_audio) * 44100 * 2 * 1 / 1000
            self.current_size_bytes -= old_size
        
        # Evict least recently used items if needed
        while self.current_size_bytes + audio_size_bytes > self.max_size_bytes and self.cache:
            oldest_key, oldest_audio = self.cache.popitem(last=False)  # Remove from the beginning (oldest)
            oldest_size = len(oldest_audio) * 44100 * 2 * 1 / 1000
            self.current_size_bytes -= oldest_size
            if ENABLE_PERF_LOGS:
                print(f">>> [cache] Evicted {os.path.basename(oldest_key)} ({oldest_size/1024/1024:.1f}MB)")
        
        # Add new item
        self.cache[file_path] = audio
        self.current_size_bytes += audio_size_bytes
        if ENABLE_PERF_LOGS:
            print(f">>> [cache] Added {os.path.basename(file_path)} ({audio_size_bytes/1024/1024:.1f}MB, cache size: {self.current_size_bytes/1024/1024:.1f}MB)")