import sys
import os
import wave
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QTabWidget,
    QTextEdit, QPushButton, QFileDialog, QLabel, QLineEdit,
    QMessageBox, QStatusBar, QHBoxLayout, QFrame
)
from PyQt6.QtCore import QObject, QThread, pyqtSignal, Qt
from PyQt6.QtGui import QFont
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
from scipy.io import wavfile


os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class AnalysisWorker(QObject):
    """
    Handles the heavy lifting (API calls, model inference) in a separate thread
    to keep the GUI responsive.
    """

    status_update = pyqtSignal(str)
    analysis_complete = pyqtSignal(str, str) 
    error_occurred = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.tokenizer = None
        self.model = None

    def load_model(self):
        """Loads the sentiment analysis model. Emits status updates."""
        try:
            if self.model is None:
                self.status_update.emit("Loading emotion analysis model... (this may take a moment)")
                
                model_name = "michellejieli/emotion_text_classifier"
                
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name, trust_remote_code=False)
                self.status_update.emit("Model loaded successfully.")
        except OSError as e:

            error_message = (
                "Failed to download the model from Hugging Face Hub.\n\n"
                "Please check your internet connection and ensure that a firewall is not blocking access to huggingface.co.\n\n"
                f"Details: {e}"
            )
            self.error_occurred.emit(error_message)
            return False
        except Exception as e:
            self.error_occurred.emit(f"An unexpected error occurred while loading the model: {e}")
            return False
        return True

    def run_analysis(self, mode, text_input=None, audio_path=None, key_path=None):
        """The main method that orchestrates the analysis."""
        if not self.load_model():
            return

        transcribed_text = ""
        if mode == 'audio':
            if not audio_path or not key_path:
                self.error_occurred.emit("Audio file or GCP key file not selected.")
                return

            self.status_update.emit("Transcribing audio...")
            transcribed_text = self._transcribe_audio(audio_path, key_path)
            if transcribed_text is None:
                return
            
            if not transcribed_text:
                 self.status_update.emit("Transcription complete, but no speech was detected.")
                 self.analysis_complete.emit("", "N/A")
                 return
                 
            text_to_analyze = transcribed_text
        else:
            text_to_analyze = text_input

        if not text_to_analyze:
            self.error_occurred.emit("No text to analyze.")
            return

        self.status_update.emit("Analyzing sentiment...")
        sentiment = self._analyze_sentiment(text_to_analyze)
        if sentiment:
            self.analysis_complete.emit(transcribed_text, sentiment)
        
        self.status_update.emit("Analysis complete.")

    def _transcribe_audio(self, audio_path, key_path):
        """
        Uses Google Cloud Speech-to-Text to transcribe an audio file.
        This version automatically handles both mono and stereo WAV files.
        """
        try:
            from google.cloud import speech
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = key_path


            sample_rate, audio_data = wavfile.read(audio_path)
            
            if audio_data.ndim > 1 and audio_data.shape[1] == 2:
                self.status_update.emit("Stereo audio detected. Converting to mono...")

                audio_data = audio_data.mean(axis=1).astype(audio_data.dtype)
            
            content = audio_data.tobytes()


            client = speech.SpeechClient()
            audio = speech.RecognitionAudio(content=content)
            config = speech.RecognitionConfig(
                encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=sample_rate,
                language_code='en-US',
                enable_automatic_punctuation=True
            )
            
            response = client.recognize(config=config, audio=audio)
            return "".join(result.alternatives[0].transcript for result in response.results)
        except Exception as e:
            self.error_occurred.emit(f"Audio processing failed: {e}")
            return None
    
    def _analyze_sentiment(self, text):
        """Analyzes emotions using the pre-loaded emotion classifier model."""
        try:
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            with torch.no_grad():
                logits = self.model(**inputs).logits
            
            predicted_class_id = logits.argmax().item()
            emotion = self.model.config.id2label[predicted_class_id]
            return emotion.capitalize()
        except Exception as e:
            self.error_occurred.emit(f"Emotion analysis failed: {e}")
            return None



class EmotionAnalyzerApp(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Emotion Analyzer (MELD)")
        self.setGeometry(100, 100, 700, 550)


        self.worker_thread = QThread()
        self.worker = AnalysisWorker()
        self.worker.moveToThread(self.worker_thread)

        self.worker.status_update.connect(self.update_status_bar)
        self.worker.analysis_complete.connect(self.display_results)
        self.worker.error_occurred.connect(self.show_error_message)

        self.worker_thread.start()


        self.init_ui()

    def init_ui(self):

        main_widget = QWidget()
        main_layout = QVBoxLayout()
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)


        tabs = QTabWidget()
        text_tab = QWidget()
        audio_tab = QWidget()

        tabs.addTab(text_tab, "Analyze from Text")
        tabs.addTab(audio_tab, "Analyze from Audio File")


        text_tab_layout = QVBoxLayout()
        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText("Enter text here...")
        self.text_input.setFont(QFont("Arial", 12))
        analyze_text_btn = QPushButton("Analyze Text")
        analyze_text_btn.clicked.connect(self.start_text_analysis)
        text_tab_layout.addWidget(self.text_input)
        text_tab_layout.addWidget(analyze_text_btn)
        text_tab.setLayout(text_tab_layout)


        audio_tab_layout = QVBoxLayout()

        audio_file_layout = QHBoxLayout()
        select_audio_btn = QPushButton("Select Audio File (.wav)")
        select_audio_btn.clicked.connect(self.select_audio_file)
        self.audio_file_path_label = QLineEdit("No file selected")
        self.audio_file_path_label.setReadOnly(True)
        audio_file_layout.addWidget(select_audio_btn)
        audio_file_layout.addWidget(self.audio_file_path_label)


        key_file_layout = QHBoxLayout()
        select_key_btn = QPushButton("Select GCP Key File (.json)")
        select_key_btn.clicked.connect(self.select_key_file)
        self.key_file_path_label = QLineEdit("No file selected")
        self.key_file_path_label.setReadOnly(True)
        key_file_layout.addWidget(select_key_btn)
        key_file_layout.addWidget(self.key_file_path_label)

        analyze_audio_btn = QPushButton("Transcribe and Analyze Audio")
        analyze_audio_btn.clicked.connect(self.start_audio_analysis)

        audio_tab_layout.addLayout(audio_file_layout)
        audio_tab_layout.addLayout(key_file_layout)
        audio_tab_layout.addWidget(analyze_audio_btn)
        audio_tab_layout.addStretch() # Pushes widgets to the top
        audio_tab.setLayout(audio_tab_layout)


        results_frame = QFrame()
        results_frame.setFrameShape(QFrame.Shape.StyledPanel)
        results_layout = QVBoxLayout()
        results_frame.setLayout(results_layout)

        transcribed_label = QLabel("Transcribed Text:")
        self.transcribed_text_display = QTextEdit()
        self.transcribed_text_display.setReadOnly(True)
        self.transcribed_text_display.setFixedHeight(100)

        sentiment_layout = QHBoxLayout()
        predicted_sentiment_label = QLabel("Predicted Emotion:")
        predicted_sentiment_label.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        self.result_label = QLabel("N/A")
        self.result_label.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        sentiment_layout.addWidget(predicted_sentiment_label)
        sentiment_layout.addWidget(self.result_label)
        sentiment_layout.addStretch()

        results_layout.addWidget(transcribed_label)
        results_layout.addWidget(self.transcribed_text_display)
        results_layout.addLayout(sentiment_layout)


        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.update_status_bar("Ready")


        main_layout.addWidget(tabs)
        main_layout.addWidget(results_frame)


    def start_text_analysis(self):
        text = self.text_input.toPlainText().strip()
        if not text:
            self.show_error_message("Text input is empty.")
            return
        self.clear_results()
        self.worker.run_analysis(mode='text', text_input=text)

    def start_audio_analysis(self):
        audio_path = self.audio_file_path_label.text()
        key_path = self.key_file_path_label.text()
        if audio_path == "No file selected" or key_path == "No file selected":
            self.show_error_message("Please select both an audio file and a key file.")
            return
        self.clear_results()
        self.worker.run_analysis(mode='audio', audio_path=audio_path, key_path=key_path)

    def select_audio_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Audio File", "", "WAV Files (*.wav)")
        if file_path:
            self.audio_file_path_label.setText(file_path)

    def select_key_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select GCP Key File", "", "JSON Files (*.json)")
        if file_path:
            self.key_file_path_label.setText(file_path)
            
    def update_status_bar(self, message):
        self.status_bar.showMessage(message)

    def display_results(self, transcribed_text, emotion):
        """Displays results with color-coding for different emotions."""
        self.transcribed_text_display.setText(transcribed_text)
        self.result_label.setText(emotion.upper())
        
        # Color coding for different emotions
        emotion_colors = {
            'JOY': 'green',
            'NEUTRAL': 'gray',
            'SADNESS': 'blue',
            'ANGER': 'red',
            'FEAR': 'purple',
            'DISGUST': 'brown',
            'SURPRISE': 'orange'
        }
        
        # Extract the base emotion (remove confidence if present)
        base_emotion = emotion.split('(')[0].strip().upper()
        color = emotion_colors.get(base_emotion, 'black')
        self.result_label.setStyleSheet(f"color: {color};")


    def show_error_message(self, message):
        QMessageBox.critical(self, "Error", message)
        self.update_status_bar("Error occurred.")

    def clear_results(self):
        self.transcribed_text_display.clear()
        self.result_label.setText("N/A")
        self.result_label.setStyleSheet("color: black;")
    
    def closeEvent(self, event):
        """Ensure the worker thread is properly shut down."""
        self.worker_thread.quit()
        self.worker_thread.wait()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = EmotionAnalyzerApp()
    window.show()  
    window.worker.load_model() 
    sys.exit(app.exec())

