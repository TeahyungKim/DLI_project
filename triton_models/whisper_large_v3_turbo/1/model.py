import triton_python_backend_utils as pb_utils
import numpy as np
import torch
import json
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import io
import soundfile as sf

class TritonPythonModel:
    def initialize(self, args):
        self.model_id = "openai/whisper-large-v3-turbo"
        print(f"Loading Whisper model: {self.model_id}...")
        
        # Triton이 할당한 Device ID 사용
        device_id = args.get("model_instance_device_id", "0")
        self.device = f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        ).to(self.device)

        self.processor = AutoProcessor.from_pretrained(self.model_id)

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=self.device,
        )
        
        print(f"Whisper model loaded successfully on {self.device}")
    
    def execute(self, requests):
        MODEL_NAME = "[Whisper-Large-v3-Turbo]"
        import time
        import os
        responses = []
        
        print(f"=" * 20)
        for request in requests:
            print(f"-" * 20)

            req_start_time = time.perf_counter()
            try:
                audio_input = pb_utils.get_input_tensor_by_name(request, "AUDIO_FILE")
                audio_data = audio_input.as_numpy().flatten()[0]
                
                # Handle file path input
                if isinstance(audio_data, bytes):
                    try:
                        path_str = audio_data.decode('utf-8')
                        if os.path.exists(path_str):
                            audio_data = path_str
                    except:
                        pass

                input_desc = "binary data"
                if isinstance(audio_data, bytes):
                    input_desc = f"{len(audio_data)} bytes"
                elif isinstance(audio_data, str):
                    input_desc = f"file path: {audio_data}"
                
                print(f"[{MODEL_NAME}] Processing audio input: {input_desc}")
                
                input_process_end = time.perf_counter()
                print(f"[{MODEL_NAME}][Profile] Input processing: {(input_process_end - req_start_time)*1000:.2f} ms")

                # Performance measurement
                import os
                start_time = time.perf_counter()

                result = self.pipe(
                    audio_data,
                    return_timestamps=False,
                    generate_kwargs={"language": "korean"}
                )
                
                end_time = time.perf_counter()
                inference_time = end_time - start_time
                print(f"[{MODEL_NAME}][Profile] Whisper Inference: {inference_time*1000:.2f} ms")
                
                # Calculate audio duration for RTF
                audio_duration = 0
                try:
                    # Handle bytes input (could be path or content)
                    if isinstance(audio_data, bytes):
                        try:
                            # Try decoding as path first
                            path_str = audio_data.decode('utf-8')
                            if os.path.exists(path_str):
                                with sf.SoundFile(path_str) as f:
                                    audio_duration = len(f) / f.samplerate
                            else:
                                raise ValueError("Not a file path")
                        except:
                            # Treat as binary content
                            with sf.SoundFile(io.BytesIO(audio_data)) as f:
                                audio_duration = len(f) / f.samplerate
                    elif isinstance(audio_data, str) and os.path.exists(audio_data):
                         with sf.SoundFile(audio_data) as f:
                            audio_duration = len(f) / f.samplerate
                except Exception as e:
                    print(f"[{MODEL_NAME}] Warning: Could not calculate audio duration: {e}")

                print(f"[{MODEL_NAME}][Profile] Inference time: {inference_time:.4f} sec")
                if audio_duration > 0:
                    print(f"[{MODEL_NAME}][Profile] Audio duration: {audio_duration:.2f} sec")
                    print(f"[{MODEL_NAME}][Profile] Real-Time Factor (RTF): {inference_time / audio_duration:.4f}")

                transcription = result["text"]
                
                print(f"[{MODEL_NAME}] Transcription: {transcription}")
                
                output_tensor = pb_utils.Tensor(
                    "TRANSCRIPTION",
                    np.array([transcription.encode('utf-8')], dtype=np.object_)
                )
                
                response = pb_utils.InferenceResponse(output_tensors=[output_tensor])
                responses.append(response)
                
                post_process_end = time.perf_counter()
                print(f"[{MODEL_NAME}][Profile] Post-processing: {(post_process_end - end_time)*1000:.2f} ms")
                print(f"[{MODEL_NAME}][Profile] Total Request Time: {(post_process_end - req_start_time)*1000:.2f} ms")
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                error_message = f"[{MODEL_NAME}] Error during Whisper inference: {str(e)}"
                print(error_message)
                error_response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(error_message)
                )
                responses.append(error_response)
        
        return responses
    
    def finalize(self):
        print('[{MODEL_NAME}] Cleaning up Whisper model...')
