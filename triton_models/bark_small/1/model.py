import triton_python_backend_utils as pb_utils
import numpy as np
import torch
from transformers import BarkModel, AutoProcessor
import scipy.io.wavfile
import io
import time

class TritonPythonModel:
    def initialize(self, args):
        self.model_id = "suno/bark-small"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Loading Bark-Small model: {self.model_id} on {self.device}...")
        
        # Bark는 Tokenizer 대신 Processor를 사용합니다.
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        
        # fp16을 사용하여 메모리 사용량 감소 및 속도 향상
        self.model = BarkModel.from_pretrained(
            self.model_id, 
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)
        
        # Bark의 기본 샘플링 레이트는 24kHz 입니다.
        self.sampling_rate = 24000
        
        # 경고 방지: pad_token_id 설정
        self.model.generation_config.pad_token_id = 10000
        
        print(f"Bark-Small model loaded successfully on {self.device}")

    def execute(self, requests):
        responses = []
        
        for request in requests:
            try:
                # Get input text
                text_input = pb_utils.get_input_tensor_by_name(request, "TEXT")
                text_obj = text_input.as_numpy().flatten()[0]
                if isinstance(text_obj, bytes):
                    text = text_obj.decode('utf-8')
                else:
                    text = text_obj
                
                print(f"Input text: {text[:50]}...")

                # Generate audio using Bark
                # voice_preset="v2/ko_speaker_6" : 한국어 남성 화자
                inputs = self.processor(
                    text, 
                    voice_preset="v2/ko_speaker_6", 
                    return_tensors="pt"
                )
                
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # attention_mask가 없는 경우 추가 (경고 방지)
                if "attention_mask" not in inputs:
                    inputs["attention_mask"] = torch.ones(inputs["input_ids"].shape, device=self.device, dtype=torch.long)

                with torch.no_grad():
                    # Bark 생성 (coarse -> fine -> audio)
                    # measure duration
                    start_time = time.time()
                    audio_array = self.model.generate(**inputs, pad_token_id=10000)
                    time_taken = time.time() - start_time
                    print(f"Audio generation took {time_taken:.2f} seconds.")
                    audio_array = audio_array.cpu().numpy().squeeze()
                
                # Normalize and convert to int16 for better compatibility
                # float32 -> int16 변환 (표준 WAV 포맷)
                max_val = np.max(np.abs(audio_array))
                if max_val > 0:
                    audio_array = audio_array / max_val * 0.9  # Clipping 방지
                
                audio_int16 = (audio_array * 32767).astype(np.int16)

                # Convert to binary stream (WAV)
                buffer = io.BytesIO()
                scipy.io.wavfile.write(buffer, rate=self.sampling_rate, data=audio_int16)
                audio_bytes = buffer.getvalue()
                
                print(f"Audio generated: {len(audio_bytes)} bytes")
                
                # Create output tensor
                output_tensor = pb_utils.Tensor(
                    "GENERATED_AUDIO",
                    np.array([audio_bytes], dtype=np.object_)
                )
                
                responses.append(pb_utils.InferenceResponse(output_tensors=[output_tensor]))
                
            except Exception as e:
                error_msg = f"Error generating audio: {str(e)}"
                print(error_msg)
                responses.append(pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(error_msg)
                ))
        
        return responses

    def finalize(self):
        print("Cleaning up Bark-Small model...")
