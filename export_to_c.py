"""Export quantized TFLite model weights to C header files for Arduino.

Extracts INT8 weights, INT32 biases, and quantization parameters,
then generates PROGMEM arrays and integer multiplier/shift values
for the custom inference engine.
"""

import os
import numpy as np
import tensorflow as tf

from config import TFLITE_MODEL_PATH, C_HEADER_DIR, ARDUINO_DIR


def quantize_multiplier(real_multiplier):
    """Convert floating-point multiplier to fixed-point (multiplier, shift).

    TFLite uses Q31 format: real_multiplier = quantized_multiplier * 2^(-shift)
    where quantized_multiplier is in [0.5, 1.0) represented as int32 in [2^30, 2^31).
    """
    if real_multiplier == 0.0:
        return 0, 0

    shift = 0
    while real_multiplier < 0.5:
        real_multiplier *= 2.0
        shift += 1
    while real_multiplier >= 1.0:
        real_multiplier /= 2.0
        shift -= 1

    # Convert to Q31
    q = int(round(real_multiplier * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        shift -= 1

    return q, shift


def extract_layer_info(interpreter):
    """Extract layer weights, biases, and quantization params from TFLite model."""
    tensor_details = interpreter.get_tensor_details()
    layers = []

    # Find conv and dense layers by looking for weight tensors
    # In TFLite, weights typically follow the pattern of the layer name
    weight_tensors = []
    for detail in tensor_details:
        name = detail["name"].lower()
        # Weights are typically 2D+ tensors that aren't input/output
        if detail["shape"].size >= 2 and "sequential" in name:
            weight_tensors.append(detail)

    # Group by layer: each conv/dense has weights + bias
    # Order: conv1 weights, conv1 bias, conv2 weights, conv2 bias, ...
    layer_names = ["conv1", "conv2", "conv3", "dense_out"]
    layer_idx = 0

    i = 0
    while i < len(weight_tensors) and layer_idx < len(layer_names):
        detail = weight_tensors[i]
        shape = detail["shape"]

        # Skip 1D tensors (biases) when looking for weights
        if len(shape) == 1:
            i += 1
            continue

        layer_info = {
            "name": layer_names[layer_idx],
            "weight_detail": detail,
            "weight_data": interpreter.get_tensor(detail["index"]),
            "weight_quant": detail["quantization_parameters"],
        }

        # Look for the next 1D tensor as bias
        for j in range(i + 1, len(weight_tensors)):
            if len(weight_tensors[j]["shape"]) == 1:
                layer_info["bias_detail"] = weight_tensors[j]
                layer_info["bias_data"] = interpreter.get_tensor(weight_tensors[j]["index"])
                break

        layers.append(layer_info)
        layer_idx += 1
        i += 1

    return layers


def extract_model_info(tflite_path):
    """Extract all necessary info from TFLite model."""
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    # Get all tensor details for finding intermediate quantization params
    all_details = interpreter.get_tensor_details()

    info = {
        "input_scale": input_details["quantization_parameters"]["scales"][0],
        "input_zero": input_details["quantization_parameters"]["zero_points"][0],
        "output_scale": output_details["quantization_parameters"]["scales"][0],
        "output_zero": output_details["quantization_parameters"]["zero_points"][0],
        "tensors": all_details,
    }

    # Extract weights and biases for each layer
    # We'll do this by iterating through ops in the model
    layers = []
    layer_names = ["conv1", "conv2", "conv3", "dense_out"]
    layer_idx = 0

    for detail in all_details:
        tensor_data = interpreter.get_tensor(detail["index"])
        shape = tuple(detail["shape"])
        qparams = detail["quantization_parameters"]
        scales = qparams.get("scales", np.array([]))
        zeros = qparams.get("zero_points", np.array([]))

        if len(scales) == 0:
            continue

        # Conv1D weights in TFLite: [filters, kernel_size, in_channels]
        # Dense weights: [out_features, in_features]
        if len(shape) == 3 and layer_idx < 3:
            # Conv weight tensor
            layers.append({
                "name": layer_names[layer_idx],
                "type": "conv1d",
                "weights": tensor_data,
                "weight_shape": shape,
                "weight_scale": scales,
                "weight_zero": zeros,
            })
            layer_idx += 1
        elif len(shape) == 2 and layer_idx == 3:
            # Dense weight tensor
            layers.append({
                "name": layer_names[layer_idx],
                "type": "dense",
                "weights": tensor_data,
                "weight_shape": shape,
                "weight_scale": scales,
                "weight_zero": zeros,
            })
            layer_idx += 1
        elif len(shape) == 1 and len(layers) > 0 and "bias" not in layers[-1]:
            # Bias tensor (follows its layer's weights)
            if tensor_data.dtype == np.int32 or tensor_data.dtype == np.int64:
                layers[-1]["bias"] = tensor_data.astype(np.int32)
            elif tensor_data.dtype == np.float32:
                # Convert float bias to int32 using scales
                layers[-1]["bias"] = tensor_data
            else:
                layers[-1]["bias"] = tensor_data

    # Extract activation quantization parameters from intermediate tensors
    # These are the output quantization params for each layer
    activation_tensors = []
    for detail in all_details:
        qparams = detail["quantization_parameters"]
        scales = qparams.get("scales", np.array([]))
        zeros = qparams.get("zero_points", np.array([]))
        shape = tuple(detail["shape"])

        # Activation tensors are typically 3D [1, length, channels] for conv outputs
        # or 2D [1, features] for dense
        if len(scales) > 0 and len(shape) >= 2:
            if shape[0] == 1:  # batch dim
                activation_tensors.append({
                    "name": detail["name"],
                    "shape": shape,
                    "scale": float(scales[0]),
                    "zero": int(zeros[0]),
                })

    info["layers"] = layers
    info["activations"] = activation_tensors

    return info


def format_c_array(data, name, dtype="int8_t", progmem=True, per_line=16):
    """Format a numpy array as a C array string."""
    flat = data.flatten()
    progmem_str = " PROGMEM" if progmem else ""
    lines = [f"const {dtype}{progmem_str} {name}[{len(flat)}] = {{"]

    for i in range(0, len(flat), per_line):
        chunk = flat[i:i+per_line]
        vals = ", ".join(str(int(v)) for v in chunk)
        comma = "," if i + per_line < len(flat) else ""
        lines.append(f"    {vals}{comma}")

    lines.append("};")
    return "\n".join(lines)


def generate_weights_header(info, output_path):
    """Generate model_weights.h with all weights and biases in PROGMEM."""
    lines = [
        "#ifndef MODEL_WEIGHTS_H",
        "#define MODEL_WEIGHTS_H",
        "",
        "#include <avr/pgmspace.h>",
        "#include <stdint.h>",
        "",
        "// Auto-generated from TFLite INT8 model",
        "// DO NOT EDIT MANUALLY",
        "",
    ]

    for layer in info["layers"]:
        name = layer["name"]
        weights = layer["weights"]
        shape = layer["weight_shape"]

        lines.append(f"// Layer: {name}")
        lines.append(f"// Weight shape: {shape}")
        lines.append(format_c_array(weights, f"{name}_weights", "int8_t"))
        lines.append("")

        if "bias" in layer:
            bias = layer["bias"]
            if bias.dtype == np.float32:
                lines.append(f"// Bias (float, needs conversion): {bias.shape}")
                lines.append(format_c_array(bias.view(np.int32), f"{name}_bias", "int32_t"))
            else:
                lines.append(format_c_array(bias, f"{name}_bias", "int32_t"))
            lines.append("")

    lines.extend(["", "#endif // MODEL_WEIGHTS_H", ""])
    content = "\n".join(lines)

    with open(output_path, "w") as f:
        f.write(content)
    print(f"Weights header saved to {output_path}")


def generate_quant_params_header(info, output_path):
    """Generate quant_params.h with quantization scales and multipliers."""
    lines = [
        "#ifndef QUANT_PARAMS_H",
        "#define QUANT_PARAMS_H",
        "",
        "#include <stdint.h>",
        "",
        "// Auto-generated quantization parameters",
        "// DO NOT EDIT MANUALLY",
        "",
        f"// Input quantization",
        f"#define INPUT_SCALE {info['input_scale']:.10f}f",
        f"#define INPUT_ZERO_POINT {int(info['input_zero'])}",
        "",
        f"// Output quantization",
        f"#define OUTPUT_SCALE {info['output_scale']:.10f}f",
        f"#define OUTPUT_ZERO_POINT {int(info['output_zero'])}",
        "",
    ]

    # Per-layer quantization parameters
    # For the custom inference engine, we need:
    # 1. Weight zero point per layer
    # 2. Output scale/zero per layer activation
    # 3. Precomputed multiplier/shift for requantization

    input_scale = info["input_scale"]

    for i, layer in enumerate(info["layers"]):
        name = layer["name"].upper()
        w_scale = float(layer["weight_scale"][0]) if len(layer["weight_scale"]) == 1 else float(layer["weight_scale"][0])
        w_zero = int(layer["weight_zero"][0]) if len(layer["weight_zero"]) > 0 else 0

        lines.append(f"// Layer: {layer['name']}")
        lines.append(f"#define {name}_WEIGHT_ZERO {w_zero}")

        # Find the output activation scale for this layer
        # Use activation tensors if available, otherwise estimate
        if i < len(info.get("activations", [])):
            act = info["activations"][i]
            out_scale = act["scale"]
            out_zero = act["zero"]
        else:
            # Fallback: use a reasonable default
            out_scale = w_scale * input_scale
            out_zero = 0

        lines.append(f"#define {name}_OUTPUT_SCALE {out_scale:.10f}f")
        lines.append(f"#define {name}_OUTPUT_ZERO {out_zero}")

        # Compute real multiplier: M = input_scale * weight_scale / output_scale
        if i == 0:
            real_m = input_scale * w_scale / out_scale if out_scale > 0 else 0
        else:
            prev_act = info["activations"][i-1] if i-1 < len(info.get("activations", [])) else None
            prev_scale = prev_act["scale"] if prev_act else input_scale
            real_m = prev_scale * w_scale / out_scale if out_scale > 0 else 0

        q_mult, q_shift = quantize_multiplier(real_m)
        lines.append(f"#define {name}_MULTIPLIER {q_mult}L")
        lines.append(f"#define {name}_SHIFT {q_shift}")
        lines.append("")

        # Update input_scale for next layer
        input_scale = out_scale

    # Model architecture constants
    lines.extend([
        "// Model architecture",
        "#define MODEL_INPUT_LEN 128",
        "#define MODEL_NUM_CLASSES 5",
        "",
        "// Layer dimensions",
        "#define CONV1_FILTERS 8",
        "#define CONV1_KERNEL 5",
        "#define CONV1_STRIDE 2",
        "#define CONV1_OUT_LEN 62",
        "",
        "#define CONV2_FILTERS 16",
        "#define CONV2_KERNEL 3",
        "#define CONV2_STRIDE 2",
        "#define CONV2_OUT_LEN 30",
        "",
        "#define CONV3_FILTERS 16",
        "#define CONV3_KERNEL 3",
        "#define CONV3_STRIDE 2",
        "#define CONV3_OUT_LEN 14",
        "",
        "#define DENSE_IN 16",
        "#define DENSE_OUT 5",
        "",
        "#endif // QUANT_PARAMS_H",
        "",
    ])

    content = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(content)
    print(f"Quantization params header saved to {output_path}")


def export_model(tflite_path=TFLITE_MODEL_PATH):
    """Main export function."""
    print(f"Parsing TFLite model: {tflite_path}")
    info = extract_model_info(tflite_path)

    print(f"\nModel info:")
    print(f"  Input: scale={info['input_scale']:.6f}, zero={info['input_zero']}")
    print(f"  Output: scale={info['output_scale']:.6f}, zero={info['output_zero']}")
    print(f"  Layers found: {len(info['layers'])}")

    for layer in info["layers"]:
        name = layer["name"]
        shape = layer["weight_shape"]
        n_params = np.prod(shape)
        has_bias = "bias" in layer
        print(f"  {name}: weights{shape} ({n_params} params), bias={'yes' if has_bias else 'no'}")

    # Generate headers in output dir
    weights_path = os.path.join(C_HEADER_DIR, "model_weights.h")
    quant_path = os.path.join(C_HEADER_DIR, "quant_params.h")

    generate_weights_header(info, weights_path)
    generate_quant_params_header(info, quant_path)

    # Also copy to Arduino directory if it exists
    if os.path.isdir(ARDUINO_DIR):
        import shutil
        shutil.copy2(weights_path, os.path.join(ARDUINO_DIR, "model_weights.h"))
        shutil.copy2(quant_path, os.path.join(ARDUINO_DIR, "quant_params.h"))
        print(f"\nHeaders also copied to {ARDUINO_DIR}")

    # Print flash estimate
    total_weight_bytes = sum(np.prod(l["weight_shape"]) for l in info["layers"])
    total_bias_bytes = sum(len(l.get("bias", [])) * 4 for l in info["layers"])
    print(f"\nFlash estimate:")
    print(f"  Weights (INT8): {total_weight_bytes} bytes")
    print(f"  Biases (INT32): {total_bias_bytes} bytes")
    print(f"  Total: {total_weight_bytes + total_bias_bytes} bytes")

    return info


if __name__ == "__main__":
    export_model()
