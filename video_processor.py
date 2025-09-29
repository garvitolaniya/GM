import os
import datetime
import cv2
from pydub import AudioSegment
from PyQt6.QtWidgets import QMessageBox, QFileDialog
from pathlib import Path

class VideoProcessor:
    def __init__(self):
        self.data_dir = Path("DATA")
        self.video_dir = self.data_dir / "video"
        self.audio_dir = self.data_dir / "audio"
        self._ensure_directories()

    def _ensure_directories(self):
        """Ensure all required directories exist."""
        self.data_dir.mkdir(exist_ok=True)
        self.video_dir.mkdir(exist_ok=True)
        self.audio_dir.mkdir(exist_ok=True)

    def _generate_timestamp_filename(self, original_filename, ext):
        """Generate a filename with timestamp."""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = Path(original_filename).stem
        return f"{base_name}_{timestamp}{ext}"

    def process_mp4(self, input_file_path):
        """
        Process an MP4 file to extract audio and video components.
        Returns the path to the generated WAV file.
        """
        try:
            # Generate filenames with timestamps
            video_filename = self._generate_timestamp_filename(input_file_path, ".mp4")
            audio_filename = self._generate_timestamp_filename(input_file_path, ".wav")
            
            # Save paths
            video_save_path = str(self.video_dir / video_filename)
            audio_save_path = str(self.audio_dir / audio_filename)
            
            # Load and extract audio using pydub
            audio = AudioSegment.from_file(input_file_path, format="mp4")
            audio.export(audio_save_path, format="wav")
            
            # Load and save video without audio using OpenCV
            cap = cv2.VideoCapture(input_file_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_save_path, fourcc, fps, (width, height))
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                out.write(frame)
            
            # Release resources
            cap.release()
            out.release()
            
            return audio_save_path

        except Exception as e:
            raise Exception(f"Error processing video: {str(e)}")

def select_mp4_file():
    """Open a file dialog to select an MP4 file."""
    file_dialog = QFileDialog()
    file_path, _ = file_dialog.getOpenFileName(
        None,
        "Select MP4 File",
        "",
        "MP4 Files (*.mp4)"
    )
    return file_path if file_path else None

def confirm_wav_file(wav_path):
    """Show a confirmation dialog for the WAV file."""
    msg = QMessageBox()
    msg.setIcon(QMessageBox.Icon.Question)
    msg.setText(f"Would you like to use the generated audio file for analysis?\n\n{wav_path}")
    msg.setWindowTitle("Confirm Audio File")
    msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
    return msg.exec() == QMessageBox.StandardButton.Yes