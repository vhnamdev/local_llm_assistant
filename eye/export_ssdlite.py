"""PC-only pretrained SSDLite MobileNetV3-Large candidate; never replaces the selected YOLO."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .quantize import digest, image_and_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new export directory')
    plan = json.loads((Path(__file__).parent / 'models/quantization_plan.json').read_text())
    if set(plan['calibration']) & set(plan['evaluation']):
        raise ValueError('Calibration/evaluation overlap')
    for name in plan['calibration'] + plan['evaluation']:
        for rel in (f'images/train2017/{name}', f'labels/train2017/{Path(name).with_suffix(".txt")}'):
            path = args.data / rel
            if (digest(path) if path.is_file() else None) != plan['files'][rel]:
                raise ValueError(f'Changed smoke data: {rel}')
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    categories = weights.meta['categories']
    names = {i: label for i, label in enumerate(c for c in categories if c not in ('__background__', 'N/A'))}
    mapping = torch.tensor([list(names.values()).index(c) if c in names.values() else -1 for c in categories])
    torch.set_num_threads(2)

    class Export(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
            self.register_buffer('mapping', mapping)

        def forward(self, images):
            prediction = self.model([images[0]])[0]
            return torch.cat((prediction['boxes'], prediction['scores'][:, None],
                              self.mapping[prediction['labels']].float()[:, None]), dim=1)[None]

    model = Export().eval()
    args.out.mkdir(parents=True)
    (args.out / 'plan.json').write_text(json.dumps({**plan, 'candidate': 'ssdlite320_mobilenet_v3_large',
                                                  'calibration_sizes': [320]}, indent=2))
    fp32 = args.out / 'ssdlite_fp32.onnx'
    with torch.inference_mode():
        torch.onnx.export(model, torch.zeros(1, 3, 320, 320), str(fp32), opset_version=17,
                          input_names=['images'], output_names=['detections'],
                          dynamic_axes={'detections': {1: 'detections'}}, dynamo=False)
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    prepared = args.out / 'ssdlite_prepared.onnx'
    quant_pre_process(str(fp32), str(prepared), skip_symbolic_shape=True)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.images = iter(plan['calibration'])

        def get_next(self):
            name = next(self.images, None)
            if name is None:
                return None
            frame, _ = image_and_labels(args.data, name)
            image = torch.from_numpy(frame).permute(2, 0, 1)[None].flip(1).float() / 255
            return {'images': F.interpolate(image, size=(320, 320), mode='bilinear', align_corners=False).numpy()}

    target = args.out / 'ssdlite_int8.onnx'
    quantize_static(str(prepared), str(target), Reader(), quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=['Conv'], activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, per_channel=True,
                    extra_options={'WeightSymmetric': True})
    for path, precision in ((fp32, 'fp32'), (target, 'int8_conv_qdq')):
        graph = onnx.load(str(path))
        for key, value in {'names': str(names), 'nimo_fixed_size': '320', 'nimo_precision': precision}.items():
            meta = graph.metadata_props.add(); meta.key = key; meta.value = value
        onnx.checker.check_model(graph); onnx.save(graph, str(path))
    result = {'candidate': 'ssdlite320_mobilenet_v3_large',
              'scope': 'COCO training-image development smoke; no independent or robot-camera accuracy claim.',
              'artifacts': {p.name: {'sha256': digest(p), 'bytes': p.stat().st_size} for p in (fp32, target)}}
    (args.out / 'export.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
