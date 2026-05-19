# -*- coding: utf-8 -*-
import librosa
import numpy as np
import soundfile
from scipy.io import wavfile
import python_speech_features as psf


def mfcc2(wav_path, delta=2):
    """
    Extract MFCC (Mel Frequency Cepstral Coefficients) features from audio file.
    
    This function reads a WAV file and computes MFCC features using the python_speech_features library.
    The MFCC features are commonly used in speech recognition tasks.
    
    Args:
        wav_path (str): Path to the WAV audio file
        delta (int): Derivative order (default is 2, but not used in current implementation)
    
    Returns:
        numpy.ndarray: MFCC features with shape (n_frames, 13) as float32
    """
    sr, y = wavfile.read(wav_path)
    mfcc_feat = psf.mfcc(y, sr, nfilt=64, numcep=13)
    return mfcc_feat.astype(np.float32)


def get_bit_depth(audio_path):
    """
    Get the bit depth and sample rate information of a WAV file.
    
    This function reads a WAV file and determines its bit depth (8, 16, 24, or 32 bits)
    based on the data type of the audio samples.
    
    Args:
        audio_path (str): Path to the WAV audio file
    
    Returns:
        None: Prints the sample rate, bit depth, and value range to console
    """
    sample_rate, audio_data = wavfile.read(audio_path)
    
    bit_depth = audio_data.dtype.itemsize * 8
    
    print(f"Sample Rate: {sample_rate} Hz")
    print(f"Bit Depth: {bit_depth} bits")
    
    if bit_depth == 8:
        min_val = 0
        max_val = 255
    elif bit_depth == 16:
        min_val = -32768
        max_val = 32767
    elif bit_depth == 24:
        min_val = -8388608
        max_val = 8388607
    elif bit_depth == 32:
        min_val = -2147483648
        max_val = 2147483647
    else:
        raise ValueError(f"Unsupported bit depth: {bit_depth} bits")
    
    print(f"Value Range: {min_val} to {max_val}")


if __name__ == '__main__':
    audio_path = r'F:\ASR\GMMRecognition\commands\train\知道\hwwenping_知道.wav'
    mfcc_feat = mfcc2(audio_path, delta=2)
    print(mfcc_feat.shape)
