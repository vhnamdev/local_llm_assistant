"""Export whole-utterance CTC ONNX plus a dynamic INT8 candidate (quality must be measured)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .inference import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Preserve exports; choose a new directory')
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    torch.set_num_threads(1)
    model, config = load_checkpoint(args.checkpoint)
    args.out.mkdir(parents=True)
    sample = torch.randn(1, 100, config['audio']['n_mels'])
    fp32 = args.out / 'ear_fp32.onnx'; int8 = args.out / 'ear_int8.onnx'
    with torch.inference_mode():
        torch.onnx.export(model, sample, str(fp32), opset_version=17, dynamo=False,
                          input_names=['features'], output_names=['logits'],
                          dynamic_axes={'features': {1: 'frames'}, 'logits': {1: 'output_frames'}})
    onnx.checker.check_model(onnx.load(str(fp32)))
    quantize_dynamic(str(fp32), str(int8), op_types_to_quantize=['MatMul', 'GRU'],
                     weight_type=QuantType.QInt8, per_channel=True)
    # ORT does not quantize this exported GRU; record partial coverage explicitly.
    from collections import Counter
    operators = dict(Counter(node.op_type for node in onnx.load(str(int8)).graph.node))
    options = ort.SessionOptions(); options.intra_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    sessions = {p.name: ort.InferenceSession(str(p), sess_options=options, providers=['CPUExecutionProvider'])
                for p in (fp32, int8)}
    checks = []
    for length in (1, 9, 100, 113):
        x = torch.randn(1, length, config['audio']['n_mels'])
        with torch.inference_mode():
            expected = model(x).numpy()
        outputs = {name: session.run(None, {'features': x.numpy()})[0] for name, session in sessions.items()}
        np.testing.assert_allclose(outputs[fp32.name], expected, rtol=1e-4, atol=1e-5)
        if outputs[int8.name].shape != expected.shape or not np.isfinite(outputs[int8.name]).all():
            raise ValueError('Invalid INT8 output')
        checks.append({'frames': length, 'int8_max_logit_difference': float(np.max(np.abs(outputs[int8.name] - expected)))})
    result = {'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'config': config, 'streaming_export': False, 'quality_validated': False,
              'int8_operator_counts': operators, 'gru_int8': False,
              'artifacts': {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                            for p in (fp32, int8)}, 'checks': checks}
    (args.out / 'export.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
