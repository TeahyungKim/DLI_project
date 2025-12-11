import triton_python_backend_utils as pb_utils
import numpy as np
import torch
from transformers import VitsModel, AutoTokenizer
import scipy.io.wavfile
import io
import re
import librosa
from num2words import num2words
import uroman as ur

class TritonPythonModel:
    def initialize(self, args):
        self.model_id = "facebook/mms-tts-kor"
        device_id = args.get("model_instance_device_id", "0")
        self.device = f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"

        print(f"Loading MMS-TTS model: {self.model_id} on {self.device}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = VitsModel.from_pretrained(self.model_id).to(self.device)
        self.ur = ur.Uroman()
        
        print(f"MMS-TTS model loaded successfully on {self.device}")

    def preprocess_text(self, text):
        def replace_num(match):
            num = match.group()
            try:
                return num2words(num, lang='ko')
            except:
                return num
        clean_text = re.sub(r'\d+', replace_num, text)
        return clean_text

    def execute(self, requests):
        MODEL_NAME = "[MMS-TTS-Kor]"
        import time
        responses = []
        print(f"=" * 20)
        for request in requests:
            print(f"-" * 20)
            req_start_time = time.perf_counter()
            try:
                # Get input text
                text_input = pb_utils.get_input_tensor_by_name(request, "TEXT")
                text_obj = text_input.as_numpy().flatten()[0]
                if isinstance(text_obj, bytes):
                    text = text_obj.decode('utf-8')
                else:
                    text = text_obj
                
                print(f"[{MODEL_NAME}] Original text: {text[:50]}...")
                
                input_process_end = time.perf_counter()
                print(f"[{MODEL_NAME}][Profile] Input processing: {(input_process_end - req_start_time)*1000:.2f} ms")
                
                # 1. Preprocess text (Number -> Korean)
                text = self.preprocess_text(text)
                text = self.ur.romanize_string(text)
                text = re.sub(r'[^a-zA-Z0-9\s.,?!]', '', text)
                print(f"[{MODEL_NAME}] Processed text: {text}")
                                
                preprocess_end = time.perf_counter()
                print(f"[{MODEL_NAME}][Profile] Text Preprocessing: {(preprocess_end - input_process_end)*1000:.2f} ms")

                # Generate audio
                inputs = self.tokenizer(text, return_tensors="pt")
                
                tokenization_end = time.perf_counter()
                print(f"[{MODEL_NAME}][Profile] Tokenization: {(tokenization_end - preprocess_end)*1000:.2f} ms")
                
                # Debug: Check if tokens are generated correctly

                input_ids = inputs['input_ids']
                print(f"[{MODEL_NAME}] Tokenized shape: {input_ids.shape}")
                
                if input_ids.shape[1] <= 2:  # Usually just [BOS, EOS] if empty
                    print("[{MODEL_NAME}] WARNING: Input text resulted in empty tokens! 'uroman' might be missing.")

                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Performance measurement
                start_time = time.perf_counter()

                with torch.no_grad():
                    output = self.model(**inputs).waveform
                    audio_array = output.cpu().numpy().squeeze()
                
                end_time = time.perf_counter()
                inference_time = end_time - start_time
                print(f"[{MODEL_NAME}][Profile] MMS Inference: {inference_time*1000:.2f} ms")
                
                # Calculate audio duration
                sample_rate = self.model.config.sampling_rate
                audio_duration = len(audio_array) / sample_rate
                
                print(f"[{MODEL_NAME}][Profile] Inference time: {inference_time:.4f} sec")
                print(f"[{MODEL_NAME}][Profile] Generated audio duration: {audio_duration:.2f} sec")
                if audio_duration > 0:
                    print(f"[{MODEL_NAME}][Profile] Real-Time Factor (RTF): {inference_time / audio_duration:.4f}")

                # Normalize and convert to int16 for better compatibility
                # VITS output is float32, sometimes exceeding [-1, 1] or too quiet
                max_val = np.max(np.abs(audio_array))
                if max_val > 0:
                    audio_array = audio_array / max_val * 0.9  # Leave some headroom
                
                # Convert to int16 (standard WAV format)
                audio_array = (audio_array * 32767).astype(np.int16)

                # Convert to binary stream (WAV)
                buffer = io.BytesIO()
                scipy.io.wavfile.write(buffer, rate=sample_rate, data=audio_array)
                audio_bytes = buffer.getvalue()
                
                wav_conversion_end = time.perf_counter()
                print(f"[{MODEL_NAME}][Profile] WAV Conversion: {(wav_conversion_end - end_time)*1000:.2f} ms")
                
                print(f"[{MODEL_NAME}] Audio generated: {len(audio_bytes)} bytes")
                
                # Create output tensor
                output_tensor = pb_utils.Tensor(
                    "GENERATED_AUDIO",
                    np.array([audio_bytes], dtype=np.object_)
                )
                
                responses.append(pb_utils.InferenceResponse(output_tensors=[output_tensor]))
                
                total_end = time.perf_counter()
                print(f"[{MODEL_NAME}][Profile] Total Request Time: {(total_end - req_start_time)*1000:.2f} ms")
                
            except Exception as e:
                error_msg = f"[{MODEL_NAME}]Error generating audio: {str(e)}"
                print(error_msg)
                responses.append(pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(error_msg)
                ))
        
        return responses

    def finalize(self):
        print("[{MODEL_NAME}] Cleaning up MMS-TTS model...")
