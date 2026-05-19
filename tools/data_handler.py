import os
import shutil


def organize_audio_files(root, dest):
    """
    Organize audio files into category-specific directories.
    
    This function moves WAV files from a source directory to a destination directory,
    organizing them into subdirectories based on their category labels extracted from
    the filename.
    
    Args:
        root (str): Source directory containing WAV files
        dest (str): Destination directory for organized files
    
    Returns:
        None: Moves files to organized structure
    """
    if not os.path.exists(dest):
        os.makedirs(dest)

    for wav in os.listdir(root):
        name, ext = os.path.splitext(wav)
        label = name.split("_")[1]

        wav_path = os.path.join(root, wav)
        dest_dir = os.path.join(dest, label)
        
        if not os.path.exists(dest_dir):
            os.makedirs(dest_dir)
        
        dest_path = os.path.join(dest_dir, wav)
        shutil.move(wav_path, dest_dir)


if __name__ == '__main__':
    root_dir = r'F:\ASR\GMMRecognition\data\test'
    dest_dir = r'F:\ASR\GMMRecognition\commands\test'
    organize_audio_files(root_dir, dest_dir)