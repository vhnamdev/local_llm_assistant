import importlib.util
import tempfile
from pathlib import Path
import unittest

import numpy as np

from .detector import YoloDetector
from .benchmark_quantization import matched_gt


@unittest.skipUnless(importlib.util.find_spec('onnx') and importlib.util.find_spec('onnxruntime'),'Install optional quantization requirements')
class OnnxTests(unittest.TestCase):
    def model(self,path,boxes,names="{0:'person'}"):
        import onnx
        from onnx import helper,TensorProto,numpy_helper
        value=numpy_helper.from_array(np.asarray(boxes,dtype=np.float32)[None])
        node=helper.make_node('Constant',[],['detections'],value=value)
        graph=helper.make_graph([node],'fixture',
            [helper.make_tensor_value_info('images',TensorProto.FLOAT,[1,3,'height','width'])],
            [helper.make_tensor_value_info('detections',TensorProto.FLOAT,list(value.dims))])
        model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)],ir_version=10)
        meta=model.metadata_props.add();meta.key='names';meta.value=names
        onnx.save(model,str(path))

    def test_one_call_preserves_resize_coordinates_confidence_and_nms(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'fixture.onnx'
            self.model(path,[[32,16,96,48,.9,0],[32,16,96,48,.8,0]])
            detector=YoloDetector(path)
            boxes=detector.detect(np.zeros((80,160,3),np.uint8),320)
            np.testing.assert_allclose(boxes,[[16,8,48,24,.9,0]],atol=1e-6)
            self.assertEqual(detector.network_calls,1)
            with self.assertRaises(ValueError):detector.detect(np.zeros((80,160)),320)
            self.assertEqual(detector.network_calls,1)

    def test_invalid_metadata_and_nonfinite_output_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'fixture.onnx'
            self.model(path,[[0,0,1,1,.9,0]],names='{}')
            with self.assertRaises(ValueError):YoloDetector(path)
            self.model(path,[[0,0,1,1,float('nan'),0]])
            detector=YoloDetector(path)
            with self.assertRaises(ValueError):detector.detect(np.zeros((80,160,3),np.uint8))

    def test_fixed_size_candidate_restores_coordinates_and_thread_budget(self):
        import onnx
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'fixture.onnx'
            self.model(path,[[32,32,96,96,.9,0]])
            model=onnx.load(str(path));meta=model.metadata_props.add()
            meta.key='nimo_fixed_size';meta.value='320';onnx.save(model,str(path))
            detector=YoloDetector(path,threads=1)
            boxes=detector.detect(np.zeros((80,160,3),np.uint8),640)
            np.testing.assert_allclose(boxes,[[16,8,48,24,.9,0]],atol=1e-6)
            self.assertEqual(detector.session.get_session_options().intra_op_num_threads,1)
            with self.assertRaises(ValueError):YoloDetector(path,threads=0)


class MetricTests(unittest.TestCase):
    def test_matching_is_class_aware_and_one_to_one(self):
        gt=np.array([[0,0,10,10,0],[20,20,30,30,1]])
        pred=np.array([[0,0,10,10,.9,0],[0,0,10,10,.8,0],[20,20,30,30,.9,0]])
        self.assertEqual(matched_gt(pred,gt),{0})


if __name__=='__main__':unittest.main()
