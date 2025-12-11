import os
import torch
from optimum.onnxruntime import ORTModelForCausalLM
from transformers import AutoTokenizer

model_id = "beomi/Llama-3-KoEn-8B-Instruct-preview"
output_dir = "onnx_llama3_koen_8b"

print(f"Loading model {model_id} and converting to ONNX...")

try:
    model = ORTModelForCausalLM.from_pretrained(
        model_id,
        export=True,
        use_cache=True,
        use_io_binding=True,
        # provider="CUDAExecutionProvider",
        torch_dtype=torch.float16, 
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    print(f"Saving ONNX model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print("Conversion complete!")
    
    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------
    # for test
    print("Reloading model for inference on GPU...")
    
    model_gpu = ORTModelForCausalLM.from_pretrained(
        output_dir,
        provider="CUDAExecutionProvider",
        use_io_binding=True,
        use_cache=True
    )

    print("Testing inference...")
    text = "안녕하세요, 오늘 기분이 어떠신가요?"
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    
    outputs = model_gpu.generate(**inputs, max_new_tokens=50)
    print("Output:", tokenizer.decode(outputs[0], skip_special_tokens=True))

except Exception as e:
    print(f"Error during conversion: {e}")