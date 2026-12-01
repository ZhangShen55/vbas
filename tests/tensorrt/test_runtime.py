import importlib
from pathlib import Path
from types import SimpleNamespace
import unittest

class RuntimeTests(unittest.TestCase):
    def api(self):
        try: return importlib.import_module('core.inference_runtime')
        except ModuleNotFoundError: self.fail('TensorRT runtime API is not implemented')

    def test_visible_uuid_mapping_is_preserved_and_conflicts_rejected(self):
        api=self.api(); env={'CUDA_VISIBLE_DEVICES':'GPU-test'}
        api.configure_device(1,env)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'GPU-test')
        with self.assertRaises(ValueError): api.configure_device('GPU-other',env)
        with self.assertRaises(ValueError): api.configure_device('cpu',env)
        with self.assertRaises(ValueError): api.configure_device(0,{'CUDA_VISIBLE_DEVICES':''})
        env={};api.configure_device('GPU-test',env);self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'GPU-test')

    def test_defaults_are_project_anchored(self):
        api=self.api()
        self.assertEqual(api.resolve_engine_root(''),Path(api.__file__).resolve().parents[1]/'model')
        self.assertEqual(api.resolve_engine_root('private/model'),Path(api.__file__).resolve().parents[1]/'private/model')

    def test_ampere_plus_allows_verified_gpus_and_checks_software(self):
        api = self.api()
        built = {'gpu_name': 'NVIDIA GeForce RTX 4090', 'compute_capability': [8, 9], 'tensorrt': '10.13.3.9'}
        manifest = {'hardware_compatibility_level': 'AMPERE_PLUS', 'environment': built}
        on_3090 = {**built, 'gpu_name': 'NVIDIA GeForce RTX 3090', 'compute_capability': [8, 6]}
        self.assertEqual(api.validate_runtime_environment('model', manifest, on_3090), 'AMPERE_PLUS')
        self.assertEqual(api.validate_runtime_environment('model', manifest, built), 'AMPERE_PLUS')
        with self.assertRaisesRegex(ValueError, 'tensorrt'):
            api.validate_runtime_environment('model', manifest, {**on_3090, 'tensorrt': '10.10.0'})
        with self.assertRaisesRegex(ValueError, 'AMPERE_PLUS.*RTX 4070'):
            api.validate_runtime_environment('model', manifest, {**built, 'gpu_name': 'NVIDIA GeForce RTX 4070'})
        with self.assertRaisesRegex(ValueError, 'AMPERE_PLUS.*compute capability'):
            api.validate_runtime_environment('model', manifest, {**on_3090, 'compute_capability': [8, 9]})

    def test_native_engine_still_requires_matching_gpu(self):
        api = self.api()
        built = {'gpu_name': 'NVIDIA GeForce RTX 4090', 'compute_capability': [8, 9]}
        manifest = {'environment': built}
        self.assertEqual(api.validate_runtime_environment('model/4090', manifest, built), 'NONE')
        with self.assertRaisesRegex(ValueError, 'RTX 4090.*RTX 3090'):
            api.validate_runtime_environment('model/4090', manifest,
                                             {'gpu_name': 'NVIDIA GeForce RTX 3090', 'compute_capability': [8, 6]})

    def test_serialized_compatibility_must_agree_with_manifest(self):
        api = self.api()
        engine = SimpleNamespace(hardware_compatibility_level=SimpleNamespace(name='NONE'))
        with self.assertRaisesRegex(ValueError, 'person_count.*NONE.*AMPERE_PLUS'):
            api.validate_engine('person_count', engine, {}, 'AMPERE_PLUS', None)

    def test_predict_isolation_resets_nms_and_keeps_explicit_override(self):
        api=self.api()
        class Model:
            def __init__(self):self.calls=[]
            def predict(self,*args,**kwargs):self.calls.append(kwargs);return kwargs
        model=Model();api.isolate_predictions(model,[1,3,1088,1920])
        model.predict('image',agnostic_nms=True,conf=0.1)
        result=model.predict('image',conf=0.2)
        self.assertFalse(result['agnostic_nms'])
        self.assertTrue(model.calls[0]['agnostic_nms'])
        self.assertEqual(result['imgsz'],(1088,1920));self.assertTrue(result['half'])
        self.assertEqual(result['conf'],0.2)
        with self.assertRaises(ValueError): model.predict('image',stream=True)

if __name__=='__main__':unittest.main()

class RuntimeOptionTests(unittest.TestCase):
    def test_teacher_image_size_is_640_or_explicit_startup_error(self):
        from types import SimpleNamespace
        from core import inference_runtime as api
        self.assertTrue(hasattr(api,'validate_runtime_options'),'runtime configuration validation is missing')
        for value in [640,640.0,'640']:
            api.validate_runtime_options(SimpleNamespace(InferenceBackend='tensorrt',InferenceHalf=True,Teacher_Behavior_Thresd={'ImageSize':value}))
        for value in [1280,320,640.5,'invalid',None]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError,'ImageSize.*640'):
                    api.validate_runtime_options(SimpleNamespace(InferenceBackend='tensorrt',InferenceHalf=True,Teacher_Behavior_Thresd={'ImageSize':value}))
