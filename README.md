# LibriSpeech ASR Demo with Whisper

A Gradio-based web application for automatic speech recognition (ASR) using OpenAI's Whisper model on the LibriSpeech dataset, with English-to-Chinese translation support.

## Features

- **Speech-to-Text**: Transcribe English audio using OpenAI Whisper (small model)
- **Accuracy Metrics**: Calculate Word Error Rate (WER) against ground truth
- **Translation**: Translate transcribed English text to Chinese using Helsinki-NLP model
- **Dataset Browser**: Browse and test with LibriSpeech validation samples

## Requirements

- Python 3.11
- CUDA-compatible GPU (optional, for faster inference)

## Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd /path/to/asr_whisper_openslr
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate  # On macOS/Linux
   # or
   venv\Scripts\activate     # On Windows
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Start the Application

```bash
python asr_whisper_openslr.py
```

The application will:
1. Load the LibriSpeech dataset (first 100 samples in streaming mode)
2. Initialize the Whisper ASR model
3. Load the English-to-Chinese translation model
4. Launch a Gradio web interface

### Access the Web Interface

Once started, open your browser and navigate to:
```
http://127.0.0.1:7861
```

### Using the Interface

1. **Dataset Samples Tab**:
   - Enter a sample index (0-99) to select a LibriSpeech audio sample
   - Click **"Direct Transcribe & Calculate"** to transcribe and see accuracy metrics
   - Click **"Translate to Chinese"** to translate the transcription

2. **Manual Mode**:
   - Click **"Load Sample to Audio Player"** to load audio into the player
   - Use **"Transcribe from Audio Player"** for manual transcription

## Models Used

| Model | Purpose |
|-------|---------|
| `openai/whisper-small` | Speech recognition |
| `Helsinki-NLP/opus-mt-en-zh` | English to Chinese translation |

## Notes

- First run will download the required models (~1GB total)
- GPU acceleration is automatically enabled if CUDA is available
- The application uses streaming mode for the dataset to minimize memory usage

