# Required packages:
# pip install PyQt6
# pip install google-cloud-speech
# pip install transformers
# pip install torch

import sys
import os

# Set environment variables to explicitly use PyTorch backend for transformers
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" # Disable OneDNN optimizations for TensorFlow
os.environ["TRANSFORMERS_BACKEND"] = "pytorch" # Explicitly set transformers backend to PyTorch

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QTextEdit, QPushButton, QLineEdit, QLabel,
    QFileDialog, QMessageBox, QStatusBar
)
from PyQt6.QtCore import QThread, QObject, pyqtSignal, Qt
from transformers import pipeline
from google.cloud import speech_v1p1beta1 as speech

# Worker class for performing analysis in a separate thread
class AnalysisWorker(QObject):
    signal_status_update = pyqtSignal(str)
    signal_analysis_complete = pyqtSignal(str, str, str) # transcribed_text, sentiment, original_input_type
    signal_error = pyqtSignal(str)

    def __init__(self, model_pipeline):
        super().__init__()
        self.model_pipeline = model_pipeline

    def analyze_text(self, text):
        try:
            self.signal_status_update.emit("Analyzing text...")
            result = self.model_pipeline(text)
            sentiment = result[0]['label']
            self.signal_analysis_complete.emit("", sentiment, "text")
            self.signal_status_update.emit("Analysis complete.")
        except Exception as e:
            self.signal_error.emit(f"Error analyzing text: {e}")

    def transcribe_audio(self, audio_file_path, gcp_key_path):
        try:
            self.signal_status_update.emit("Transcribing audio...")
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = gcp_key_path
            client = speech.SpeechClient()

            with open(audio_file_path, 'rb') as audio_file:
                content = audio_file.read()

            audio = speech.RecognitionAudio(content=content)
            config = speech.RecognitionConfig(
                encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=16000, # Common sample rate for WAV, adjust if needed
                language_code='en-US',
            )

            response = client.recognize(config=config, audio=audio)
            transcribed_text = ""
            for result in response.results:
                transcribed_text += result.alternatives[0].transcript + " "

            if not transcribed_text.strip():
                self.signal_error.emit("No speech detected in the audio file.")
                return

            self.signal_status_update.emit("Audio transcribed. Analyzing sentiment...")
            result = self.model_pipeline(transcribed_text)
            sentiment = result[0]['label']
            self.signal_analysis_complete.emit(transcribed_text, sentiment, "audio")
            self.signal_status_update.emit("Analysis complete.")

        except Exception as e:
            self.signal_error.emit(f"Error transcribing or analyzing audio: {e}")

class EmotionAnalyzerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Emotion & Sentiment Analyzer")
        self.setGeometry(100, 100, 700, 500) # Default size

        self.model_pipeline = None
        self.worker_thread = None
        self.worker = None

        self._init_ui()
        self._load_model_async()

    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Input Selection (Tabs)
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)

        self._init_text_tab()
        self._init_audio_tab()

        # Results and Status Display Area
        results_group_layout = QVBoxLayout()
        results_group_layout.setContentsMargins(0, 20, 0, 0) # Add some top margin

        self.transcribed_text_label = QLabel("Transcribed Text:")
        results_group_layout.addWidget(self.transcribed_text_label)

        self.transcribed_text_display = QTextEdit()
        self.transcribed_text_display.setReadOnly(True)
        self.transcribed_text_display.setPlaceholderText("Transcribed text will appear here...")
        results_group_layout.addWidget(self.transcribed_text_display)

        sentiment_layout = QHBoxLayout()
        self.predicted_sentiment_label = QLabel("Predicted Sentiment:")
        self.predicted_sentiment_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        sentiment_layout.addWidget(self.predicted_sentiment_label)

        self.sentiment_result_label = QLabel("N/A")
        self.sentiment_result_label.setStyleSheet("font-size: 20px; font-weight: bold; color: gray;")
        sentiment_layout.addWidget(self.sentiment_result_label)
        sentiment_layout.addStretch() # Push sentiment label to the left

        results_group_layout.addLayout(sentiment_layout)
        main_layout.addLayout(results_group_layout)

        # Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

    def _init_text_tab(self):
        text_tab = QWidget()
        text_layout = QVBoxLayout(text_tab)

        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText("Enter text here...")
        text_layout.addWidget(self.text_input)

        self.analyze_text_button = QPushButton("Analyze Text")
        self.analyze_text_button.clicked.connect(self._start_text_analysis)
        text_layout.addWidget(self.analyze_text_button)

        self.tab_widget.addTab(text_tab, "Analyze from Text")

    def _init_audio_tab(self):
        audio_tab = QWidget()
        audio_layout = QVBoxLayout(audio_tab)

        # Audio File Selection
        audio_file_layout = QHBoxLayout()
        self.select_audio_button = QPushButton("Select Audio File (.wav)")
        self.select_audio_button.clicked.connect(self._select_audio_file)
        audio_file_layout.addWidget(self.select_audio_button)

        self.audio_file_path_display = QLineEdit()
        self.audio_file_path_display.setReadOnly(True)
        self.audio_file_path_display.setPlaceholderText("No audio file selected")
        audio_file_layout.addWidget(self.audio_file_path_display)
        audio_layout.addLayout(audio_file_layout)

        # GCP Key File Selection
        gcp_key_layout = QHBoxLayout()
        self.select_gcp_key_button = QPushButton("Select GCP Key File (.json)")
        self.select_gcp_key_button.clicked.connect(self._select_gcp_key_file)
        gcp_key_layout.addWidget(self.select_gcp_key_button)

        self.gcp_key_path_display = QLineEdit()
        self.gcp_key_path_display.setReadOnly(True)
        self.gcp_key_path_display.setPlaceholderText("No GCP key file selected")
        gcp_key_layout.addWidget(self.gcp_key_path_display)
        audio_layout.addLayout(gcp_key_layout)

        # Action Button
        self.transcribe_analyze_audio_button = QPushButton("Transcribe and Analyze Audio")
        self.transcribe_analyze_audio_button.clicked.connect(self._start_audio_analysis)
        audio_layout.addWidget(self.transcribe_analyze_audio_button)

        audio_layout.addStretch() # Push buttons to the top
        self.tab_widget.addTab(audio_tab, "Analyze from Audio File")

    def _load_model_async(self):
        self.status_bar.showMessage("Loading sentiment model (this may take a moment)...")
        # Use a temporary thread for initial model loading to avoid freezing GUI
        temp_thread = QThread()
        temp_worker = ModelLoaderWorker()
        temp_worker.moveToThread(temp_thread)
        temp_worker.signal_model_loaded.connect(self._on_model_loaded)
        temp_worker.signal_error.connect(self._show_error_message)
        temp_thread.started.connect(temp_worker.load_model)
        temp_thread.start()
        self.temp_thread = temp_thread # Keep a reference to prevent garbage collection

    def _on_model_loaded(self, model_pipeline):
        self.model_pipeline = model_pipeline
        self.status_bar.showMessage("Sentiment model loaded. Ready.")
        self.temp_thread.quit()
        self.temp_thread.wait()
        self.temp_thread = None # Release reference

    def _select_audio_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Audio File", "", "WAV Files (*.wav)")
        if file_path:
            self.audio_file_path_display.setText(file_path)

    def _select_gcp_key_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select GCP Key File", "", "JSON Files (*.json)")
        if file_path:
            self.gcp_key_path_display.setText(file_path)

    def _start_text_analysis(self):
        text = self.text_input.toPlainText().strip()
        if not text:
            self._show_error_message("Please enter some text to analyze.")
            return
        if not self.model_pipeline:
            self._show_error_message("Sentiment model is still loading. Please wait.")
            return

        self._clear_results()
        self._start_worker_thread("text", text_input=text)

    def _start_audio_analysis(self):
        audio_file_path = self.audio_file_path_display.text()
        gcp_key_path = self.gcp_key_path_display.text()

        if not audio_file_path or not os.path.exists(audio_file_path):
            self._show_error_message("Please select a valid audio file.")
            return
        if not gcp_key_path or not os.path.exists(gcp_key_path):
            self._show_error_message("Please select a valid Google Cloud Key file.")
            return
        if not self.model_pipeline:
            self._show_error_message("Sentiment model is still loading. Please wait.")
            return

        self._clear_results()
        self._start_worker_thread("audio", audio_file_path=audio_file_path, gcp_key_path=gcp_key_path)

    def _start_worker_thread(self, input_type, text_input=None, audio_file_path=None, gcp_key_path=None):
        if self.worker_thread and self.worker_thread.isRunning():
            self._show_error_message("An analysis is already in progress. Please wait for it to complete.")
            return

        self.worker_thread = QThread()
        self.worker = AnalysisWorker(self.model_pipeline)
        self.worker.moveToThread(self.worker_thread)

        self.worker.signal_status_update.connect(self.status_bar.showMessage)
        self.worker.signal_analysis_complete.connect(self._display_results)
        self.worker.signal_error.connect(self._show_error_message)

        if input_type == "text":
            self.worker_thread.started.connect(lambda: self.worker.analyze_text(text_input))
        elif input_type == "audio":
            self.worker_thread.started.connect(lambda: self.worker.transcribe_audio(audio_file_path, gcp_key_path))

        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.finished.connect(self.worker.deleteLater)
        self.worker_thread.start()

    def _display_results(self, transcribed_text, sentiment, original_input_type):
        if original_input_type == "audio":
            self.transcribed_text_display.setText(transcribed_text)
        else:
            self.transcribed_text_display.setText("N/A (Direct text input)")

        self.sentiment_result_label.setText(sentiment)
        if sentiment == "POSITIVE":
            self.sentiment_result_label.setStyleSheet("font-size: 20px; font-weight: bold; color: green;")
        elif sentiment == "NEGATIVE":
            self.sentiment_result_label.setStyleSheet("font-size: 20px; font-weight: bold; color: red;")
        else:
            self.sentiment_result_label.setStyleSheet("font-size: 20px; font-weight: bold; color: gray;")

    def _clear_results(self):
        self.transcribed_text_display.clear()
        self.sentiment_result_label.setText("N/A")
        self.sentiment_result_label.setStyleSheet("font-size: 20px; font-weight: bold; color: gray;")

    def _show_error_message(self, message):
        QMessageBox.critical(self, "Error", message)
        self.status_bar.showMessage(f"Error: {message}")
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.quit()
            self.worker_thread.wait()

# Separate worker for initial model loading
class ModelLoaderWorker(QObject):
    signal_model_loaded = pyqtSignal(object)
    signal_error = pyqtSignal(str)

    def load_model(self):
        try:
            # This will download and cache the model if not already present
            model_pipeline = pipeline("sentiment-analysis", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
            self.signal_model_loaded.emit(model_pipeline)
        except Exception as e:
            self.signal_error.emit(f"Failed to load sentiment model: {e}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = EmotionAnalyzerApp()
    window.show()
    sys.exit(app.exec())
