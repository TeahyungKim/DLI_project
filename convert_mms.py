import os
from optimum.exporters.onnx import main_export
from optimum.onnxruntime import ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoTokenizer

model_id = "facebook/mms-tts-kor"
output_dir = "onnx_mms_tts_kor"

print(f"Loading model {model_id} and converting to ONNX...")

try:
    main_export(
        model_name_or_path=model_id,
        output=output_dir,
        task="text-to-audio",
        device="cuda" # GPU 사용
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.save_pretrained(output_dir)

    if True:
        print("Applying INT8 quantization...")
        
        onnx_model_path = "model.onnx"
        
        if os.path.exists(os.path.join(output_dir, onnx_model_path)):
            quantizer = ORTQuantizer.from_pretrained(output_dir, file_name=onnx_model_path)
            qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=True)
            quantizer.quantize(save_dir=output_dir, quantization_config=qconfig)
            print(f"Quantized model saved to {output_dir}/model_quantized.onnx")
        
        print("Conversion and quantization complete!")

    # -------------------------------
    # Test Inference
    print("\nTesting inference with ONNX model...")
    import scipy.io.wavfile
    import numpy as np
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    from optimum.onnxruntime import ORTModelForCustomTasks

    model_file = "model_quantized.onnx" if os.path.exists(os.path.join(output_dir, "model_quantized.onnx")) else "model.onnx"
    print(f"Loading {model_file}...")

    model = ORTModelForCustomTasks.from_pretrained(
        output_dir,
        file_name=model_file,
        provider="CUDAExecutionProvider"
    )
    
    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    
    text = "안녕하세요, 반가워요."
    inputs = tokenizer(text, return_tensors="pt")
    
    print(f"Generating audio for: '{text}'")
    
    outputs = model(**inputs)
    
    if hasattr(outputs, "waveform"):
        audio = outputs.waveform
    elif "waveform" in outputs:
        audio = outputs["waveform"]
    else:
        audio = outputs[0]
        
    if hasattr(audio, "numpy"):
        audio = audio.numpy()
    
    audio = audio.squeeze()
    output_wav = "test_mms_output.wav"
    sample_rate = model.config.sampling_rate if hasattr(model.config, "sampling_rate") else 16000
    
    scipy.io.wavfile.write(output_wav, sample_rate, audio)
    print(f"Audio saved to {output_wav}")

except Exception as e:
    print(f"Error during conversion: {e}")
