import triton_python_backend_utils as pb_utils
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class TritonPythonModel:
    def initialize(self, args):
        self.model_id = "beomi/Llama-3-KoEn-8B-Instruct-preview"
        print(f"Loading model: {self.model_id}...")

        # Triton이 할당한 Device ID 사용
        device_id = args.get("model_instance_device_id", "0")
        self.device = f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
        ).to(self.device)
        
        # eos_token setting if pad_token is not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Llama-3 special token ids for chat (end of turn)
        self.eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        
        # just use eot_id if defined
        self.terminators = [self.eot_id] if self.eot_id != self.tokenizer.unk_token_id else [self.tokenizer.eos_token_id]
        
        print(f"Model {self.model_id} loaded successfully.")
        print(f"EOS token ID: {self.tokenizer.eos_token_id}")
        print(f"EOT token ID: {self.eot_id}")
        print(f"Terminators: {self.terminators}")

    def execute(self, requests):
        MODEL_NAME = "[Llama-3-KoEn-8B]"
        import time
        responses = []
        # batch
        print(f"=" * 20)
        for request in requests:
            print(f"-" * 20)
            req_start_time = time.perf_counter()
            try:
                prompt_tensor = pb_utils.get_input_tensor_by_name(request, "PROMPT")
                prompt_np = prompt_tensor.as_numpy()
                prompt_text = prompt_np.flatten()[0].decode('utf-8') if isinstance(prompt_np.flatten()[0], bytes) else prompt_np.flatten()[0]

                max_tokens = 256 # default
                max_tokens_tensor = pb_utils.get_input_tensor_by_name(request, "MAX_TOKENS")
                if max_tokens_tensor:
                    max_tokens = max_tokens_tensor.as_numpy().flatten()[0]

                messages = [
                    {"role": "system", "content": \
                        "너는 아이들에게 친숙한 공룡 캐릭터을 흉내내서 대답하는 AI 어시스턴트야."\
                        "아이도 이해하기 쉬운 한국어 단어만 써서 짧게 대답해줘."},
                    {"role": "user", "content": prompt_text}
                ]
                print(f"Input prompt: {prompt_text}")
                
                prompt_for_model = self.tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                input_process_end = time.perf_counter()
                print(f"[{MODEL_NAME}][Profile] Input processing & Template application: {(input_process_end - req_start_time)*1000:.2f} ms")

                print(f"[{MODEL_NAME}] Formatted prompt length: {len(prompt_for_model)} chars")
                print(f"[{MODEL_NAME}] Formatted prompt (first 300 chars): {prompt_for_model[:300]}")

                # inference
                with torch.no_grad():
                    inputs = self.tokenizer(
                        prompt_for_model, 
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                    ).to(self.model.device)
                    
                    tokenization_end = time.perf_counter()
                    print(f"[{MODEL_NAME}][Profile] Tokenization: {(tokenization_end - input_process_end)*1000:.2f} ms")
                    
                    input_token_length = inputs['input_ids'].shape[1]
                    print(f"Input token length: {input_token_length}")

                    # Performance measurement
                    start_time = time.perf_counter()

                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=int(max_tokens),
                        eos_token_id=self.terminators,
                        do_sample=True,
                        temperature=0.3,  # more deterministic
                        top_p=0.7,  # more focused
                        repetition_penalty=1.3,  # discourage repetition
                        pad_token_id=self.tokenizer.pad_token_id,
                        min_new_tokens=15,
                    )
                    
                    end_time = time.perf_counter()
                    inference_time = end_time - start_time
                    print(f"[{MODEL_NAME}][Profile] Model Generation: {inference_time*1000:.2f} ms")
                    
                    output_token_length = outputs[0].shape[0]
                    generated_tokens = output_token_length - input_token_length
                    
                    print(f"[{MODEL_NAME}][Profile] Inference time: {inference_time:.4f} sec")
                    print(f"[{MODEL_NAME}][Profile] Generated tokens: {generated_tokens}")
                    print(f"[{MODEL_NAME}][Profile] Tokens per second (TPS): {generated_tokens / inference_time:.2f}")
                    
                    generated_ids = outputs[0][input_token_length:]
                    generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                    
                    decoding_end = time.perf_counter()
                    print(f"[{MODEL_NAME}][Profile] Decoding: {(decoding_end - end_time)*1000:.2f} ms")
                    
                    full_output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                    print(f"[{MODEL_NAME}] Full output (first 200 chars): {full_output[:200]}")
                    print(f"[{MODEL_NAME}] Generated only (first 200 chars): {generated_text[:200]}")
                
                # post processing
                generated_text = generated_text.strip()

                import re
                special_patterns = [
                    r'<\|begin_of_text\|>',
                    r'<\|end_of_text\|>',
                    r'<\|start_header_id\|>',
                    r'<\|end_header_id\|>',
                    r'<\|eot_id\|>',
                ]
                for pattern in special_patterns:
                    generated_text = re.sub(pattern, '', generated_text)                
                generated_text = re.sub(r'\n\s*\n+', '\n', generated_text)
                generated_text = re.sub(r' +', ' ', generated_text)
                generated_text = generated_text.strip()

                print(f"[{MODEL_NAME}] Generated text after cleanup length: {len(generated_text)} chars")
                print(f"[{MODEL_NAME}] Final text (first 100 chars): {generated_text[:100]}")
                
                # output tensor generation
                output_tensor = pb_utils.Tensor(
                    "TEXT",
                    np.array([generated_text.encode('utf-8')], dtype=np.object_)
                )
                
                post_process_end = time.perf_counter()
                print(f"[{MODEL_NAME}][Profile] Post-processing & Cleanup: {(post_process_end - decoding_end)*1000:.2f} ms")
                print(f"[{MODEL_NAME}][Profile] Total Request Time: {(post_process_end - req_start_time)*1000:.2f} ms")
                
                # response
                response = pb_utils.InferenceResponse(output_tensors=[output_tensor])
                responses.append(response)
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                error_message = f"Error during inference: {str(e)}"
                print(error_message)
                error_response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(error_message)
                )
                responses.append(error_response)

        return responses

    def finalize(self):
        print('Cleaning up model...')
