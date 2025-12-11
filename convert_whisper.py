import os
import torch
from optimum.onnxruntime import ORTModelForSpeechSeq2Seq, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoProcessor

model_id = "openai/whisper-large-v3-turbo"
output_dir = "onnx_whisper_large_v3_turbo"

print(f"Loading model {model_id} and converting to ONNX...")

try:
    model = ORTModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        export=True,
        use_cache=True,
        use_io_binding=True,
        provider="CUDAExecutionProvider",
        dtype=torch.float16,
    )
    
    processor = AutoProcessor.from_pretrained(model_id)
    
    print(f"Saving ONNX model to {output_dir}...")
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)

    if False:    
        print("Applying INT8 quantization...")
        components = ["encoder_model", "decoder_model", "decoder_with_past_model"]
        
        for component in components:
            print(f"Quantizing {component}...")
            onnx_model_path = f"{component}.onnx"
            
            if not os.path.exists(os.path.join(output_dir, onnx_model_path)):
                continue

            quantizer = ORTQuantizer.from_pretrained(output_dir, file_name=onnx_model_path)
            qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=True)
            quantizer.quantize(save_dir=output_dir, quantization_config=qconfig)
        
        print("Conversion and quantization complete!")

except Exception as e:
    print(f"Error during conversion: {e}")
