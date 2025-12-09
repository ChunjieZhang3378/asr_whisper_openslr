import numpy as np
from datasets import load_dataset
from transformers import pipeline, MarianMTModel, MarianTokenizer
import torch
import gradio as gr
import evaluate
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*return_token_timestamps.*")
warnings.filterwarnings("ignore", message=".*Trying to convert audio.*")

# Load LibriSpeech dataset - streaming mode (no full download, loads on-demand)
print("Loading LibriSpeech dataset in streaming mode...")
ds_stream = load_dataset("librispeech_asr", "clean", split="validation", streaming=True)
# Convert first 100 samples to a list for the demo
ds = [sample for i, sample in enumerate(ds_stream) if i < 100]
print(f"Dataset loaded: {len(ds)} samples (streaming mode)")

# Setup Whisper pipeline
if torch.cuda.is_available():
    device = "cuda:0"
    torch_dtype = torch.float16
else:
    device = "cpu"
    torch_dtype = torch.float32

pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-small",
    torch_dtype=torch_dtype,
    device=device,
)

# Load translation model for English to Chinese
print("Loading English to Chinese translation model...")
translation_model_name = "Helsinki-NLP/opus-mt-en-zh"
translation_tokenizer = MarianTokenizer.from_pretrained(translation_model_name)
translation_model = MarianMTModel.from_pretrained(translation_model_name).to(device)
print("Translation model loaded!")

# Load WER metric for accuracy calculation
wer_metric = evaluate.load("wer")

def transcribe_english(audio_input):
    """Transcribe English audio to English text"""
    if audio_input is None:
        return "Please provide audio input."
    
    try:
        # Handle tuple format (sampling_rate, audio_array) from dataset
        if isinstance(audio_input, tuple):
            sampling_rate, audio_array = audio_input
            audio_input = {"array": audio_array, "sampling_rate": sampling_rate}
        
        output = pipe(
            audio_input,
            max_new_tokens=256,
            generate_kwargs={
                "task": "transcribe",
                "language": "english",
            },
        )
        return output["text"]
    except Exception as e:
        return f"Error during transcription: {str(e)}"

def translate_english_to_chinese(audio_input):
    """Translate English audio to Chinese text"""
    if audio_input is None:
        return "Please provide audio input."
    
    try:
        # Handle tuple format (sampling_rate, audio_array) from dataset
        if isinstance(audio_input, tuple):
            sampling_rate, audio_array = audio_input
            audio_input = {"array": audio_array, "sampling_rate": sampling_rate}
        
        # First transcribe to English
        english_output = pipe(
            audio_input,
            max_new_tokens=256,
            generate_kwargs={
                "task": "transcribe",
                "language": "english",
            },
        )
        
        english_text = english_output["text"].strip()
        
        # Translate English to Chinese
        inputs = translation_tokenizer(english_text, return_tensors="pt", padding=True).to(device)
        translated = translation_model.generate(**inputs)
        chinese_text = translation_tokenizer.decode(translated[0], skip_special_tokens=True)
        
        return f"English: {english_text}\n\nChinese (中文): {chinese_text}"
    except Exception as e:
        return f"Error during translation: {str(e)}"

def get_dataset_sample(sample_index):
    """Get a sample from the LibriSpeech dataset"""
    try:
        sample_index = int(sample_index)
        if sample_index < 0 or sample_index >= len(ds):
            return None, f"Invalid index. Please choose between 0 and {len(ds)-1}"
        
        sample = ds[sample_index]
        audio_array = sample["audio"]["array"]
        sampling_rate = sample["audio"]["sampling_rate"]
        text = sample["text"]
        
        # Validate audio
        audio_duration = len(audio_array) / sampling_rate
        
        info = f"Original text: {text}\n\n"
        info += f"Audio info: {audio_duration:.2f}s, {sampling_rate}Hz, {len(audio_array)} samples"
        
        return (sampling_rate, audio_array), info
    except Exception as e:
        return None, f"Error loading sample: {str(e)}"

def transcribe_and_calculate_accuracy(audio_input, original_text):
    """Transcribe audio and calculate WER accuracy"""
    if audio_input is None:
        return "Please load a sample first.", ""
    
    try:
        
        # Handle tuple format from Gradio
        if isinstance(audio_input, tuple):
            sampling_rate, audio_array = audio_input
            # Ensure audio is numpy array and properly formatted
            if not isinstance(audio_array, np.ndarray):
                audio_array = np.array(audio_array)
            
            # Normalize audio to float32 if needed
            if audio_array.dtype == np.int16:
                audio_array = audio_array.astype(np.float32) / 32768.0
            elif audio_array.dtype == np.int32:
                audio_array = audio_array.astype(np.float32) / 2147483648.0
            
            audio_duration = len(audio_array) / sampling_rate
            
            # Check if audio is actually silent or too quiet
            audio_rms = np.sqrt(np.mean(audio_array**2))
            
            if audio_rms < 0.001:
                return "⚠️ Error: Audio appears to be silent or too quiet. Try another sample.", ""
            
            audio_input = {"array": audio_array, "sampling_rate": sampling_rate}
        else:
            audio_duration = "unknown"
        
        # Transcribe with return_timestamps to avoid hallucination
        output = pipe(
            audio_input,
            max_new_tokens=256,
            generate_kwargs={
                "task": "transcribe",
                "language": "english",
            },
            return_timestamps=False,
        )
        predicted_text = output["text"].strip()
        
        # Extract original text from the display format
        if "Original text: " in original_text:
            lines = original_text.split("\n")
            reference_text = lines[0].replace("Original text: ", "").strip()
        else:
            reference_text = original_text.strip()
        
        # Calculate WER (Word Error Rate)
        wer_score = wer_metric.compute(predictions=[predicted_text], references=[reference_text])
        accuracy = (1 - wer_score) * 100  # Convert to accuracy percentage
        
        result = f"🎤 Audio Duration: {audio_duration:.2f} seconds\n\n" if isinstance(audio_duration, float) else ""
        result += f"Whisper Transcription:\n{predicted_text}\n\n"
        result += f"Original Text:\n{reference_text}\n\n"
        result += f"📊 Accuracy: {accuracy:.2f}%\n"
        result += f"📉 WER (Word Error Rate): {wer_score:.4f}\n\n"
        
        # Add warning if accuracy is very low
        if accuracy < 50:
            result += "⚠️ Warning: Low accuracy detected. This might indicate:\n"
            result += "  • Audio didn't load properly\n"
            result += "  • Audio is too short or silent\n"
            result += "  • Try loading a different sample"
        
        return result, predicted_text
    except Exception as e:
        return f"Error: {str(e)}", ""

def translate_dataset_sample(predicted_text):
    """Translate the transcribed text to Chinese"""
    if not predicted_text or predicted_text == "":
        return "Please transcribe first before translating."
    
    try:
        # Translate English to Chinese
        inputs = translation_tokenizer(predicted_text, return_tensors="pt", padding=True).to(device)
        translated = translation_model.generate(**inputs)
        chinese_text = translation_tokenizer.decode(translated[0], skip_special_tokens=True)
        
        return f"English: {predicted_text}\n\nChinese (中文): {chinese_text}"
    except Exception as e:
        return f"Error during translation: {str(e)}"



# Create Gradio interface
with gr.Blocks(title="LibriSpeech ASR with Whisper") as demo:
    gr.Markdown("# LibriSpeech ASR Demo with Whisper")
    gr.Markdown("Transcribe English audio using OpenAI Whisper model")
    
    with gr.Tab("Dataset Samples"):
        gr.Markdown("### Browse LibriSpeech Dataset Samples")
        
        with gr.Row():
            sample_idx = gr.Number(
                label="Sample Index", 
                value=0, 
                precision=0,
                info=f"Choose a sample from 0 to {len(ds)-1}"
            )
            direct_transcribe_btn = gr.Button("Direct Transcribe & Calculate", variant="primary")
        
        with gr.Row():
            translate_direct_btn = gr.Button("Translate to Chinese", variant="secondary")
        
        transcription_output = gr.Textbox(label="Transcription & Accuracy", lines=10)
        predicted_text_state = gr.State("")
        translation_output = gr.Textbox(label="Chinese Translation", lines=5)
        
        gr.Markdown("---")
        gr.Markdown("### Manual Mode")
        
        with gr.Row():
            load_btn = gr.Button("Load Sample to Audio Player", variant="secondary")
        
        dataset_audio = gr.Audio(label="Dataset Audio")
        dataset_text = gr.Textbox(label="Original Transcription", lines=2)
        
        with gr.Row():
            transcribe_dataset_btn = gr.Button("Transcribe from Audio Player", variant="secondary")
        
        # Direct transcription (bypasses Gradio audio widget)
        def direct_transcribe(sample_idx):
            try:
                import numpy as np
                sample_idx = int(sample_idx)
                if sample_idx < 0 or sample_idx >= len(ds):
                    return f"Invalid index. Choose 0-{len(ds)-1}", ""
                
                sample = ds[sample_idx]
                audio_array = np.array(sample["audio"]["array"], dtype=np.float32)
                sampling_rate = sample["audio"]["sampling_rate"]
                reference_text = sample["text"]
                
                # Transcribe directly
                output = pipe(
                    {"array": audio_array, "sampling_rate": sampling_rate},
                    max_new_tokens=256,
                    generate_kwargs={"task": "transcribe", "language": "english"},
                    return_timestamps=False,
                )
                predicted_text = output["text"].strip()
                
                # Calculate accuracy
                wer_score = wer_metric.compute(predictions=[predicted_text], references=[reference_text])
                accuracy = (1 - wer_score) * 100
                
                audio_duration = len(audio_array) / sampling_rate
                
                result = f"Audio Duration: {audio_duration:.2f} seconds\n\n"
                result += f"Whisper Transcription:\n{predicted_text}\n\n"
                result += f"Original Text:\n{reference_text}\n\n"
                result += f"Accuracy: {accuracy:.2f}%\n"
                result += f"WER (Word Error Rate): {wer_score:.4f}"
                
                return result, predicted_text
            except Exception as e:
                return f"Error: {str(e)}", ""
        
        # Button actions
        direct_transcribe_btn.click(
            fn=direct_transcribe,
            inputs=[sample_idx],
            outputs=[transcription_output, predicted_text_state]
        )
        
        translate_direct_btn.click(
            fn=translate_dataset_sample,
            inputs=[predicted_text_state],
            outputs=[translation_output]
        )
        
        load_btn.click(
            fn=get_dataset_sample,
            inputs=[sample_idx],
            outputs=[dataset_audio, dataset_text]
        )
        
        transcribe_dataset_btn.click(
            fn=transcribe_and_calculate_accuracy,
            inputs=[dataset_audio, dataset_text],
            outputs=[transcription_output, predicted_text_state]
        )

demo.launch(debug=True, server_name="127.0.0.1", server_port=7861)