import importlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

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
        self.assertEqual(api.resolve_engine_root(''),Path(api.__file__).resolve().parents[1]/'model/3090')
        self.assertEqual(api.resolve_engine_root('private/model'),Path(api.__file__).resolve().parents[1]/'private/model')

    def test_engine_gpu_model_selects_subdirectory(self):
        api = self.api()
        for model in ('3090', '4070', '4090'):
            with self.subTest(model=model):
                self.assertEqual(api.resolve_engine_root('', model), api.PROJECT_ROOT / 'model' / model)
                self.assertEqual(api.resolve_engine_root('private/model', model), api.PROJECT_ROOT / 'private/model' / model)

    def test_engine_gpu_model_must_match_visible_gpu(self):
        api = self.api()
        settings = SimpleNamespace(InferenceBackend='tensorrt', InferenceHalf=True,
                                   EngineRoot='', EngineGPUModel='4070')
        resolver = Mock(prepare_model_path=lambda path: path)
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.get_device_name.return_value = 'NVIDIA GeForce RTX 3090'
        with patch.dict('sys.modules', {'torch': SimpleNamespace(cuda=cuda)}):
            with patch.object(api, 'validate_bundle') as validate:
                with self.assertRaisesRegex(ValueError, 'RTX 4070.*RTX 3090'):
                    api.load_models(settings, resolver)
                self.assertEqual(validate.call_args.args[0], api.PROJECT_ROOT / 'model/4070')
        resolver.cleanup.assert_called_once_with()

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
