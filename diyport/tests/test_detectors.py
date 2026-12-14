# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the detectors package: the shared YOLO/SSD post-processing,
backend selection, and the Edge TPU / OpenVINO helpers. Skipped if numpy
isn't importable; no accelerator is needed. The OpenVINO runtime tests build
tiny models in memory and run them on OpenVINO's CPU plugin (skipped without
`pip install openvino`).
"""
import io
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    import numpy as np
    from diyport.detect import detectors
    from diyport.detect import modeld
    from diyport.detect.detectors import postprocess
    from diyport.detect.detectors import edgetpu
    from diyport.detect.detectors import cpu
    from diyport.detect.detectors import openvino as ovdet
    from diyport.detect.detectors.edgetpu import EdgeTpuDetector
    from diyport.detect.detectors.shared import SharedDetector
    from diyport.detect.detectors.shared import RemoteDetector
    _IMPORT_ERR = None
except Exception as exc:  # numpy missing, etc.
    detectors = None
    _IMPORT_ERR = exc

try:
    import openvino as ov
    from openvino import opset13 as ops
except Exception:  # not installed, or too old for opset13
    ov = None


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestMapObjectType(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(postprocess.map_object_type("person"), "person")
        for v in ("car", "bus", "truck", "bicycle", "motorbike", "train", "boat", "aeroplane"):
            self.assertEqual(postprocess.map_object_type(v), "vehicle", v)
        for a in ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"):
            self.assertEqual(postprocess.map_object_type(a), "animal", a)

    def test_unmapped(self):
        for u in ("toaster", "banana", "traffic light", ""):
            self.assertIsNone(postprocess.map_object_type(u))

    def test_strips_whitespace(self):
        self.assertEqual(postprocess.map_object_type("  person\n"), "person")


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestRawHeads(unittest.TestCase):
    def setUp(self):
        self.anchors = postprocess.load_anchors()
        self.labels = postprocess.load_labels()

    def _zeros(self, size):
        # 3 heads at strides 8/16/32; 3 anchors per head; 85 channels each
        # (4 box + 1 objectness + 80 classes)
        return [np.zeros((1, 255, size // s, size // s), dtype=np.float32) for s in (8, 16, 32)]

    def test_all_zero_yields_nothing(self):
        boxes, classes, scores = postprocess.post_process_raw_heads(
            self._zeros(640), self.anchors, (640, 640))
        self.assertIsNone(boxes)
        self.assertIsNone(classes)
        self.assertIsNone(scores)

    def _one_person(self, size):
        outs = self._zeros(size)
        # strong person (COCO class 0) at the centre cell of the stride-8 head,
        # anchor 0. Channels: [0:4]=box, [4]=objectness, [5+cls]=class prob.
        g, c = outs[0], size // 16
        g[0, 0:4, c, c] = 0.5
        g[0, 4, c, c] = 1.0
        g[0, 5 + 0, c, c] = 1.0
        return postprocess.post_process_raw_heads(outs, self.anchors, (size, size))

    def test_one_person_detection(self):
        boxes, classes, scores = self._one_person(640)
        self.assertIsNotNone(boxes)
        self.assertIn(0, list(classes))
        self.assertGreater(float(max(scores)), 0.9)
        self.assertEqual(self.labels[0], "person")
        x1, y1, x2, y2 = boxes[0]
        self.assertLessEqual(x1, x2)
        self.assertLessEqual(y1, y2)
        # centre cell (40,40) at stride 8 decodes to ~(324,324)
        self.assertAlmostEqual((x1 + x2) / 2, 324, delta=1)

    def test_input_size_sets_stride(self):
        boxes, _, _ = self._one_person(320)
        x1, _, x2, _ = boxes[0]
        self.assertAlmostEqual((x1 + x2) / 2, 164, delta=1)  # cell 20 at stride 8


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestUltralytics(unittest.TestCase):
    def _pred(self, rows):
        out = np.zeros((1, len(rows), 85), dtype=np.float32)
        for i, (xywh, obj, cls) in enumerate(rows):
            out[0, i, :4] = xywh
            out[0, i, 4] = obj
            out[0, i, 5 + cls] = 1.0
        return out

    def test_pixel_boxes(self):
        out = self._pred([((100, 100, 20, 40), 0.9, 2)])
        boxes, classes, scores = postprocess.post_process_ultralytics(out)
        np.testing.assert_allclose(boxes[0], [90, 80, 110, 120])
        self.assertEqual(int(classes[0]), 2)

    def test_normalized_boxes_scaled(self):
        out = self._pred([((0.5, 0.5, 0.1, 0.2), 0.9, 0)])
        boxes, _, _ = postprocess.post_process_ultralytics(out, box_scale=320)
        np.testing.assert_allclose(boxes[0], [144, 128, 176, 192], atol=1e-3)

    def test_below_threshold(self):
        out = self._pred([((100, 100, 20, 40), 0.1, 0)])
        self.assertIsNone(postprocess.post_process_ultralytics(out)[0])

    def test_duplicates_suppressed(self):
        out = self._pred([((100, 100, 20, 20), 0.9, 0), ((101, 101, 20, 20), 0.8, 0)])
        boxes, _, _ = postprocess.post_process_ultralytics(out)
        self.assertEqual(len(boxes), 1)

    def test_to_results_maps_and_drops(self):
        labels = postprocess.load_labels()
        out = self._pred([((100, 100, 20, 20), 0.9, labels.index("car")),
                          ((300, 300, 20, 20), 0.95, labels.index("toaster"))])
        results = postprocess.to_results(*postprocess.post_process_ultralytics(out), labels)
        self.assertEqual([r["objectType"] for r in results], ["vehicle"])


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestNMS(unittest.TestCase):
    """Regression guard for nms_boxes: a missing '+ w[others]'/'+ h[others]'
    term makes the intersection always zero, so NMS silently keeps every
    duplicate detection."""

    def test_nms(self):
        dup = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [100, 100, 110, 110]], dtype=np.float32)
        self.assertEqual(len(postprocess.nms_boxes(dup, np.array([0.9, 0.8, 0.7], np.float32))), 2)
        heavy = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
        self.assertEqual(len(postprocess.nms_boxes(heavy, np.array([0.9, 0.8], np.float32))), 1)
        light = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=np.float32)
        self.assertEqual(len(postprocess.nms_boxes(light, np.array([0.9, 0.8], np.float32))), 2)


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestResolve(unittest.TestCase):
    def _avail(self, **ok):
        return [mock.patch.object(detectors.BACKENDS[n], "available",
                                  return_value=(ok.get(n, False), "absent"))
                for n in detectors.BACKENDS]

    def _with(self, fn, **ok):
        patches = self._avail(**ok)
        for p in patches:
            p.start()
        try:
            return fn()
        finally:
            for p in patches:
                p.stop()

    def test_auto_prefers_npu_then_tpu_then_cpu(self):
        self.assertEqual(self._with(detectors.resolve, rknn=True, edgetpu=True, cpu=True).NAME, "rknn")
        self.assertEqual(self._with(detectors.resolve, edgetpu=True, cpu=True).NAME, "edgetpu")
        self.assertEqual(self._with(detectors.resolve, cpu=True).NAME, "cpu")

    def test_auto_takes_openvino_after_tpu_before_cpu(self):
        self.assertEqual(self._with(detectors.resolve, edgetpu=True, openvino=True,
                                    cpu=True).NAME, "edgetpu")
        self.assertEqual(self._with(detectors.resolve, openvino=True, cpu=True).NAME, "openvino")

    def test_auto_none_available(self):
        with self.assertRaises(RuntimeError) as cm:
            self._with(detectors.resolve)
        self.assertIn("edgetpu: absent", str(cm.exception))

    def test_explicit_name_skips_probe(self):
        self.assertEqual(detectors.resolve(" EdgeTPU ").NAME, "edgetpu")

    def test_legacy_onnx_name_is_cpu(self):
        self.assertEqual(detectors.resolve("onnx").NAME, "cpu")

    def test_model_extension_selects_backend(self):
        self.assertEqual(detectors.resolve("auto", "/x/y.rknn").NAME, "rknn")
        self.assertEqual(detectors.resolve("auto", "/x/y.tflite").NAME, "edgetpu")
        self.assertEqual(detectors.resolve("auto", "/x/y.ONNX").NAME, "cpu")
        self.assertEqual(detectors.resolve("auto", "/x/yolo.xml").NAME, "openvino")

    def test_unknown_name(self):
        with self.assertRaises(ValueError):
            detectors.resolve("tpu9000")


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestSharedDetector(unittest.TestCase):
    def test_uses_http_url_when_configured(self):
        with mock.patch.object(modeld, "discover",
                               return_value=("url", "http://inference:8090")), \
                mock.patch.object(modeld, "http_request",
                                  return_value=[{"label": "person", "score": 0.9,
                                                 "box": [1, 2, 3, 4]}]) as post:
            got = modeld.send(modeld.discover(), np.zeros((4, 4, 3), np.uint8))
        self.assertEqual(got[0]["label"], "person")
        post.assert_called_once()

    def test_maps_key_labels_and_filters(self):
        found = [
            {"label": "car", "score": 0.8, "box": [1, 2, 3, 4]},
            {"label": "person", "score": 0.9, "box": [5, 6, 7, 8]},
            {"label": "toaster", "score": 0.7, "box": [0, 0, 1, 1]},
        ]
        with mock.patch.object(modeld, "discover", return_value=("url", "http://d")), \
                mock.patch.object(modeld, "send", return_value=found):
            det = SharedDetector()
            results = det.detect(np.zeros((10, 20, 3), np.uint8), min_score=0.85)
        self.assertEqual([r["objectType"] for r in results], ["person"])
        self.assertEqual(results[0]["box"], (5.0, 6.0, 7.0, 8.0))

    def test_explicit_name(self):
        self.assertIs(detectors.resolve("shared"), SharedDetector)
        self.assertIs(detectors.resolve("remote"), RemoteDetector)

    def test_remote_uses_the_configured_url_only(self):
        with mock.patch.object(modeld, "remote_url", return_value="http://r"), \
                mock.patch.object(modeld, "send",
                                  return_value=[{"label": "person", "score": 0.9,
                                                 "box": [1, 2, 3, 4]}]) as post:
            results = RemoteDetector().detect(np.zeros((4, 4, 3), np.uint8))
        self.assertEqual(results[0]["objectType"], "person")
        post.assert_called_once()

    def test_discovery_finds_a_local_http_daemon(self):
        with mock.patch.object(modeld, "http_healthy",
                               side_effect=lambda url, **kw: url == "http://127.0.0.1:8090"):
            self.assertEqual(modeld.discover(wait=0), ("url", "http://127.0.0.1:8090"))

    def test_discovery_finds_the_diy_inference_alias(self):
        with mock.patch.object(modeld, "http_healthy",
                               side_effect=lambda url, **kw: url == "http://diy-inference:8090"):
            self.assertEqual(modeld.discover(wait=0), ("url", "http://diy-inference:8090"))

    def test_health_rejects_a_different_service(self):
        body = b'{"ok":true,"service":"other","api":1}'
        with mock.patch.object(modeld, "_open", return_value=io.BytesIO(body)):
            self.assertFalse(modeld.http_healthy("http://daemon"))

    def test_health_accepts_the_legacy_key_record(self):
        body = b'{"ok":true,"model":"fixture","device":"CPU"}'
        with mock.patch.object(modeld, "_open", return_value=io.BytesIO(body)):
            self.assertTrue(modeld.http_healthy("http://daemon"))

    def test_health_rejects_an_unknown_api(self):
        for api in (0, 2, True):
            body = ('{"ok":true,"service":"diy-inference","api":%s}' % api).encode()
            with self.subTest(api=api), \
                    mock.patch.object(modeld, "_open", return_value=io.BytesIO(body)):
                self.assertFalse(modeld.http_healthy("http://daemon"))

    def test_health_rejects_a_partial_version_record(self):
        for body in (b'{"ok":true,"service":"diy-inference"}', b'{"ok":true,"api":1}'):
            with self.subTest(body=body), \
                    mock.patch.object(modeld, "_open", return_value=io.BytesIO(body)):
                self.assertFalse(modeld.http_healthy("http://daemon"))

    def test_remote_url_is_not_auto_discovery(self):
        with mock.patch.object(modeld, "remote_url", return_value="http://remote:8090"), \
                mock.patch.object(modeld, "discover", return_value=None), \
                mock.patch.object(modeld, "http_healthy", return_value=True):
            self.assertFalse(SharedDetector.available()[0])
            self.assertTrue(RemoteDetector.available()[0])

    def _local(self):
        class Local:
            NAME, input_size = "cpu", 640

            def detect(self, frame, min_score=None):
                return [{"objectType": "person", "label": "local"}]

        return Local()

    def _daemon(self, **send):
        found = mock.patch.object(modeld, "discover", return_value=("url", "http://d"))
        sent = mock.patch.object(modeld, "send", **send)
        self.addCleanup(found.stop)
        self.addCleanup(sent.stop)
        return found.start(), sent.start()

    def test_a_daemon_that_refuses_frames_leaves_the_local_backend(self):
        _, send = self._daemon(side_effect=OSError("unauthorized"))
        with mock.patch.object(detectors, "resolve_local",
                               return_value=lambda path: self._local()) as load:
            det = SharedDetector()
            for _ in range(3):
                det._next_look = 0
                self.assertEqual(det.detect(np.zeros((4, 4, 3), np.uint8))[0]["label"], "local")
        self.assertEqual(load.call_count, 1)

    def test_the_local_stand_in_is_never_a_daemon(self):
        with mock.patch.object(SharedDetector, "available", return_value=(True, "")), \
                mock.patch.object(detectors.BACKENDS["cpu"], "available",
                                  return_value=(True, "")):
            self.assertNotIn(detectors.resolve_local().NAME, ("shared", "remote"))

    def test_malformed_daemon_answer_falls_back(self):
        for bad in ([{"label": "person", "score": "x", "box": [1, 2, 3, 4]}],
                    [{"label": "person", "score": 0.9, "box": [1, 2, 3]}],
                    [{"label": "person", "score": 0.9, "box": [1, 2, 3, 4, 5]}]):
            with self.subTest(bad=bad):
                self._daemon(return_value=bad)
                det = SharedDetector(local=self._local())
                det._next_look = 0
                got = det.detect(np.zeros((4, 4, 3), np.uint8))
                self.assertEqual(got[0]["label"], "local")
                self.assertIsNone(det._daemon)

    def test_auto_discovery_does_not_send_the_remote_token(self):
        with mock.patch.object(modeld, "http_request") as post:
            modeld.send(("url", "http://local:8090"), np.zeros((2, 2, 3), np.uint8))
        self.assertEqual(post.call_args.kwargs["token"], "")

    def test_remote_detector_waits_without_local_fallback(self):
        with mock.patch.dict(os.environ, {"AIPORT_MODELD_URL": "http://remote:8090"}), \
                mock.patch.object(modeld, "remote_url", return_value="http://remote:8090"), \
                mock.patch.object(modeld, "send", side_effect=OSError("unavailable")), \
                mock.patch.object(detectors, "resolve_local",
                                  side_effect=AssertionError("local detector loaded")):
            det = RemoteDetector()
            self.assertEqual(det.detect(np.zeros((4, 4, 3), np.uint8)), [])

    def test_remote_detector_local_fallback_is_explicit(self):
        with mock.patch.dict(os.environ, {"AIPORT_MODELD_URL": "http://remote:8090",
                                          "AIPORT_MODELD_FALLBACK": "local"}), \
                mock.patch.object(modeld, "remote_url", return_value="http://remote:8090"), \
                mock.patch.object(modeld, "send", side_effect=OSError("unavailable")), \
                mock.patch.object(detectors, "resolve_local",
                                  return_value=lambda path: self._local()):
            det = RemoteDetector()
            self.assertEqual(det.detect(np.zeros((4, 4, 3), np.uint8))[0]["label"], "local")

    def test_remote_detector_sends_the_remote_token(self):
        with mock.patch.object(modeld, "remote_token", return_value="secret"), \
                mock.patch.object(modeld, "send") as send:
            RemoteDetector()._send(("url", "http://remote:8090"),
                                   np.zeros((2, 2, 3), np.uint8))
        self.assertEqual(send.call_args.kwargs["token"], "secret")

    def test_looks_for_the_daemon_once_not_every_frame(self):
        discover, _ = self._daemon(return_value=[])
        det = SharedDetector()
        for _ in range(3):
            det.detect(np.zeros((4, 4, 3), np.uint8))
        self.assertEqual(discover.call_count, 1)

    def test_moves_to_a_daemon_that_starts_later(self):
        _, send = self._daemon(return_value=[])
        det = SharedDetector(local=self._local())
        self.assertEqual(det.detect(np.zeros((4, 4, 3), np.uint8))[0]["label"], "local")
        send.assert_not_called()
        det._next_look = 0
        self.assertEqual(det.detect(np.zeros((4, 4, 3), np.uint8)), [])
        self.assertIsNone(det._fallback)
        self.assertEqual(det.input_size, 640)


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestOnnxProviders(unittest.TestCase):
    """AIPORT_ORT_PROVIDER picks Core ML when onnxruntime offers it, else CPU."""

    MAC = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    def setUp(self):
        saved = os.environ.pop("AIPORT_ORT_PROVIDER", None)
        if saved is not None:
            self.addCleanup(os.environ.__setitem__, "AIPORT_ORT_PROVIDER", saved)
        self.addCleanup(os.environ.pop, "AIPORT_ORT_PROVIDER", None)

    def test_auto_prefers_coreml(self):
        p = cpu._onnx_providers(self.MAC)
        self.assertEqual(p[0][0], "CoreMLExecutionProvider")
        self.assertEqual(p[-1], "CPUExecutionProvider")

    def test_coreml_format_follows_input_dtype(self):
        fp16 = cpu._onnx_providers(self.MAC, fp16_input=True)[0][1]
        fp32 = cpu._onnx_providers(self.MAC, fp16_input=False)[0][1]
        self.assertEqual(fp16.get("ModelFormat"), "MLProgram")
        self.assertNotIn("ModelFormat", fp32)  # NeuralNetwork, Core ML's default

    def test_compute_units_setting(self):
        # Live 18:40 the Neural Engine, shared with Frigate's Core ML detector, was the
        # bottleneck; gpu moves diy-port's model off it, in the format that's fast there.
        self.addCleanup(os.environ.pop, "AIPORT_COREML_UNITS", None)
        os.environ["AIPORT_COREML_UNITS"] = "gpu"
        opts = cpu._onnx_providers(self.MAC, fp16_input=False)[0][1]
        self.assertEqual(opts, {"MLComputeUnits": "CPUAndGPU", "ModelFormat": "MLProgram"})
        os.environ["AIPORT_COREML_UNITS"] = "ane"
        self.assertEqual(cpu._onnx_providers(self.MAC, fp16_input=False)[0][1],
                         {"MLComputeUnits": "CPUAndNeuralEngine"})
        os.environ["AIPORT_COREML_UNITS"] = "auto"
        self.assertEqual(cpu._onnx_providers(self.MAC, fp16_input=False)[0][1], {})

    def test_auto_without_coreml(self):
        self.assertEqual(cpu._onnx_providers(["CPUExecutionProvider"]),
                         ["CPUExecutionProvider"])

    def test_forced_cpu(self):
        os.environ["AIPORT_ORT_PROVIDER"] = "cpu"
        self.assertEqual(cpu._onnx_providers(self.MAC), ["CPUExecutionProvider"])

    def test_coreml_compile_failure_falls_back_to_cpu(self):
        import types

        class _IO:
            def __init__(self, name, type_, shape):
                self.name, self.type, self.shape = name, type_, shape

        class _Session:
            def __init__(self, path, so, providers):
                if providers[0] != "CPUExecutionProvider":
                    raise RuntimeError("Unable to parse ML Program")
                self.providers = providers

            def get_providers(self):
                return self.providers

            def get_inputs(self):
                return [_IO("images", "tensor(float)", [1, 3, 640, 640])]

            def get_outputs(self):
                return [_IO("output", "tensor(float)", [1, 25200, 85])]

        class _Opts:
            def add_session_config_entry(self, k, v):
                pass

        fake = types.SimpleNamespace(InferenceSession=_Session, SessionOptions=_Opts,
                                     get_available_providers=lambda: self.MAC)
        with mock.patch.dict(sys.modules, {"onnxruntime": fake}), \
                self.assertLogs("aiport-detector", "ERROR"):
            backend = cpu.CpuDetector()
        self.assertEqual(backend.provider, "CPUExecutionProvider")


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestSsd(unittest.TestCase):
    def _outs(self, rows, count=None):
        boxes = np.zeros((1, 10, 4), np.float32)
        classes = np.zeros((1, 10), np.float32)
        scores = np.zeros((1, 10), np.float32)
        for i, (yxyx, cls, score) in enumerate(rows):
            boxes[0, i], classes[0, i], scores[0, i] = yxyx, cls, score
        return boxes, classes, scores, np.array([len(rows) if count is None else count], np.float32)

    def test_decode_yxyx_to_pixels(self):
        out = self._outs([((0.25, 0.5, 0.75, 1.0), 0, 0.9)])
        boxes, classes, scores = postprocess.post_process_ssd(*out, 320)
        np.testing.assert_allclose(boxes[0], [160, 80, 320, 240])
        self.assertEqual(int(classes[0]), 0)

    def test_threshold_and_count(self):
        out = self._outs([((0, 0, 1, 1), 0, 0.9), ((0, 0, 1, 1), 2, 0.2),
                          ((0, 0, 1, 1), 2, 0.95)], count=2)
        _, classes, _ = postprocess.post_process_ssd(*out, 320)
        self.assertEqual(classes.tolist(), [0])  # 0.2 below threshold, third past count

    def test_nothing(self):
        self.assertIsNone(postprocess.post_process_ssd(*self._outs([]), 320)[0])

    def test_90_label_ids(self):
        labels = postprocess.load_labels(postprocess.LABELS_90_PATH)
        self.assertEqual(len(labels), 90)
        self.assertEqual(labels[0], "person")
        self.assertEqual(labels[2], "car")
        self.assertEqual(labels[17], "dog")  # past the "n/a" gap at id 11
        self.assertEqual(labels[11], "n/a")
        self.assertIsNone(postprocess.map_object_type(labels[11]))

    def test_output_order_by_name(self):
        def o(name, shape):
            return {"name": name, "shape": np.array(shape)}
        mobiledet = [o("TFLite_Detection_PostProcess", [1, 10, 4]),
                     o("TFLite_Detection_PostProcess:1", [1, 10]),
                     o("TFLite_Detection_PostProcess:2", [1, 10]),
                     o("TFLite_Detection_PostProcess:3", [1])]
        self.assertEqual(edgetpu._ssd_output_order(mobiledet), (0, 1, 2, 3))
        shuffled = [mobiledet[3], mobiledet[2], mobiledet[0], mobiledet[1]]
        self.assertEqual(edgetpu._ssd_output_order(shuffled), (2, 3, 1, 0))
        self.assertIsNone(edgetpu._ssd_output_order([o("Identity", [1, 6300, 85])]))


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestEdgeTpuInput(unittest.TestCase):
    def _det(self, dtype):
        d = EdgeTpuDetector.__new__(EdgeTpuDetector)  # skip delegate/model loading
        d._in = {"dtype": dtype}
        return d

    def test_uint8_raw_pixels(self):
        frame = np.array([[[0, 128, 255]]], dtype=np.uint8)
        q = self._det(np.uint8)._prepare_input(frame)
        self.assertEqual(q.shape, (1, 1, 1, 3))
        np.testing.assert_array_equal(q[0, 0, 0], [0, 128, 255])

    def test_int8_shifted(self):
        frame = np.array([[[0, 255]]], dtype=np.uint8)
        q = self._det(np.int8)._prepare_input(frame)
        self.assertEqual(q.dtype, np.int8)
        np.testing.assert_array_equal(q[0, 0, 0], [-128, 127])

    def test_float_normalized(self):
        frame = np.array([[[255]]], dtype=np.uint8)
        q = self._det(np.float32)._prepare_input(frame)
        self.assertAlmostEqual(float(q[0, 0, 0, 0]), 1.0)

@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestAnchorFree(unittest.TestCase):
    """YOLOv8/v9 [1,4+nc,N] output: xywh + class scores, no objectness."""

    def test_layout_detection(self):
        self.assertEqual(postprocess.layout([[1, 84, 2100]], 80), "anchor_free")
        self.assertEqual(postprocess.layout([[1, 25200, 85]], 80), "ultralytics")
        self.assertEqual(postprocess.layout([[1, 255, 80, 80]] * 3, 80), "raw_heads")

    def test_duplicate_suppressed_and_score_is_class_conf(self):
        out = np.zeros((1, 84, 4), dtype=np.float32)
        for col in (0, 1):  # two identical class-2 (car) boxes
            out[0, :4, col] = [160, 160, 40, 20]
            out[0, 4 + 2, col] = 0.8
        out[0, 4 + 2, 2] = 0.3  # below OBJ_THRESH
        boxes, classes, scores = postprocess.post_process_anchor_free(out)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(int(classes[0]), 2)
        self.assertAlmostEqual(float(scores[0]), 0.8, places=5)
        self.assertEqual([round(float(v), 3) for v in boxes[0]], [140.0, 150.0, 180.0, 170.0])

    def test_empty(self):
        boxes, _, _ = postprocess.post_process_anchor_free(np.zeros((1, 84, 5), np.float32))
        self.assertIsNone(boxes)


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestCropDetection(unittest.TestCase):
    """A 320x320 anchor-free model: any frame or region crop is resized to it, and its
    boxes come back in that frame's pixels (what regions.py's crops need)."""

    def _detector(self):
        import types
        seen = {}

        class _In:
            name, type, shape = "images", "tensor(float)", [1, 3, 320, 320]

        class _Out:
            shape = [1, 84, 1]

        class _Session:
            def __init__(self, path, so, providers):
                self.providers = providers

            def get_providers(self):
                return self.providers

            def get_inputs(self):
                return [_In()]

            def get_outputs(self):
                return [_Out()]

            def run(self, _names, feed):
                seen["shape"] = feed["images"].shape
                out = np.zeros((1, 84, 1), np.float32)
                out[0, :4, 0] = [100, 50, 20, 10]  # model-space xywh
                out[0, 4 + 0, 0] = 0.9  # person
                return [out]

        class _Opts:
            def add_session_config_entry(self, k, v):
                pass

        fake = types.SimpleNamespace(InferenceSession=_Session, SessionOptions=_Opts,
                                     get_available_providers=lambda: ["CPUExecutionProvider"])
        with mock.patch.dict(sys.modules, {"onnxruntime": fake}):
            det = cpu.CpuDetector()
        return det, seen

    def test_input_size_and_layout_from_graph(self):
        det, _ = self._detector()
        self.assertEqual((det.input_size, det._mode), (320, "anchor_free"))

    def test_frame_resized_and_boxes_scaled_to_it(self):
        det, seen = self._detector()
        res = det.detect(np.zeros((640, 640, 3), np.uint8))
        self.assertEqual(seen["shape"], (1, 3, 320, 320))
        self.assertEqual((res[0]["objectType"], res[0]["label"]), ("person", "person"))
        # model xyxy (90,45,110,55) at 320 -> (180,90,220,110) at 640
        self.assertEqual([round(v, 3) for v in res[0]["box"]], [180.0, 90.0, 220.0, 110.0])

    def test_non_square_crop_scales_each_axis(self):
        det, _ = self._detector()
        res = det.detect(np.zeros((160, 640, 3), np.uint8))   # 640 wide, 160 high
        self.assertEqual([round(v, 3) for v in res[0]["box"]], [180.0, 22.5, 220.0, 27.5])

    def test_min_score(self):
        det, _ = self._detector()
        self.assertEqual(det.detect(np.zeros((320, 320, 3), np.uint8), min_score=0.95), [])

    def test_resize_without_opencv(self):
        frame = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
        with mock.patch.dict(sys.modules, {"cv2": None}):
            out = postprocess.resize(frame, 2)
        self.assertEqual(out.shape, (2, 2, 3))
        self.assertTrue((out[1, 1] == frame[2, 2]).all())


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestOpenVinoDevice(unittest.TestCase):
    """AIPORT_OV_DEVICE: auto = first GPU, then NPU, then CPU; else passed through."""

    def setUp(self):
        saved = os.environ.pop("AIPORT_OV_DEVICE", None)
        if saved is not None:
            self.addCleanup(os.environ.__setitem__, "AIPORT_OV_DEVICE", saved)
        self.addCleanup(os.environ.pop, "AIPORT_OV_DEVICE", None)

    def test_auto_order(self):
        self.assertEqual(ovdet._ov_device(["CPU", "NPU", "GPU"]), "GPU")
        self.assertEqual(ovdet._ov_device(["CPU", "GPU.0", "GPU.1"]), "GPU.0")
        self.assertEqual(ovdet._ov_device(["CPU", "NPU"]), "NPU")
        self.assertEqual(ovdet._ov_device(["CPU"]), "CPU")
        self.assertEqual(ovdet._ov_device([]), "CPU")

    def test_explicit_device_passed_through(self):
        os.environ["AIPORT_OV_DEVICE"] = " npu "
        self.assertEqual(ovdet._ov_device(["CPU", "GPU"]), "NPU")  # even if not listed
        self.assertEqual(ovdet._ov_device(["CPU"], want="AUTO:GPU,CPU"), "AUTO:GPU,CPU")
        self.assertEqual(ovdet._ov_device(["CPU", "GPU"], want="Auto"), "GPU")


@unittest.skipIf(detectors is None, f"detectors unavailable ({_IMPORT_ERR})")
class TestIntelAccelerators(unittest.TestCase):
    """The sysfs probe behind available(): Intel vendor id *and* a visible /dev node."""

    def _root(self, nodes):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for cls, dev_dir, name, vendor, has_dev in nodes:
            d = os.path.join(tmp.name, "sys/class", cls, name, "device")
            os.makedirs(d)
            with open(os.path.join(d, "vendor"), "w") as f:
                f.write(vendor + "\n")
            if has_dev:
                os.makedirs(os.path.join(tmp.name, dev_dir), exist_ok=True)
                open(os.path.join(tmp.name, dev_dir, name), "w").close()
        return tmp.name

    def test_intel_gpu_and_npu(self):
        root = self._root([("drm", "dev/dri", "renderD128", "0x8086", True),
                           ("accel", "dev/accel", "accel0", "0x8086", True)])
        self.assertEqual(ovdet._intel_accelerators(root), ["GPU", "NPU"])

    def test_other_vendor_ignored(self):
        root = self._root([("drm", "dev/dri", "renderD128", "0x10de", True),  # NVIDIA
                           ("drm", "dev/dri", "renderD129", "0x8086", True)])
        self.assertEqual(ovdet._intel_accelerators(root), ["GPU"])
        self.assertEqual(ovdet._intel_accelerators(self._root(
            [("drm", "dev/dri", "renderD128", "0x1002", True)])), [])  # AMD

    def test_sysfs_without_dev_node(self):
        # A container sees the host's sysfs but no /dev/dri unless it is passed through.
        root = self._root([("drm", "dev/dri", "renderD128", "0x8086", False)])
        self.assertEqual(ovdet._intel_accelerators(root), [])

    def test_available_needs_accelerator(self):
        with mock.patch.dict(sys.modules, {"openvino": mock.MagicMock()}), \
                mock.patch.object(ovdet, "_intel_accelerators", return_value=[]):
            ok, why = ovdet.OpenVinoDetector.available()
        self.assertFalse(ok)
        self.assertIn("no Intel GPU", why)


@unittest.skipIf(detectors is None or ov is None,
                 "openvino not installed (pip install openvino)")
class TestOpenVinoRuntime(unittest.TestCase):
    """End to end on OpenVINO's CPU plugin with tiny in-memory models."""

    def setUp(self):
        import tempfile
        self._env = mock.patch.dict(os.environ, {"AIPORT_OV_DEVICE": "CPU",
                                                 "AIPORT_OV_CACHE_DIR": ""})
        self._env.start()
        self.addCleanup(self._env.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    @staticmethod
    def _identity(shape, et):
        p = ops.parameter(shape, et, name="images")
        return ov.Model([ops.result(p)], [p], "identity")

    def _save_anchor_free(self, side=320, dynamic=False):
        """[1,84,1] anchor-free output: one person box at model-space xywh (100,50,20,10),
        tied to the input so the parameter stays live."""
        shape = [1, 3, -1, -1] if dynamic else [1, 3, side, side]
        p = ops.parameter(ov.PartialShape(shape), np.float32, name="images")
        const = np.zeros((1, 84, 1), np.float32)
        const[0, :4, 0] = [100, 50, 20, 10]
        const[0, 4 + 0, 0] = 0.9  # person
        zero = ops.multiply(ops.reduce_sum(p, np.array([1, 2, 3]), keep_dims=False),
                            np.float32(0))
        out = ops.add(ops.constant(const), ops.reshape(zero, np.array([1, 1, 1]), False))
        path = os.path.join(self.tmp, "anchor_free.xml")
        ov.save_model(ov.Model([ops.result(out)], [p], "af"), path)
        return path

    def _run_prepared(self, model, frame):
        model, side = ovdet._prepare_model(ov, model)
        out = ov.Core().compile_model(model, "CPU")({0: frame})[0]
        return out, side

    def test_preprocess_uint8_nhwc_to_scaled_nchw(self):
        frame = np.random.default_rng(0).integers(0, 256, (1, 4, 4, 3), dtype=np.uint8)
        want = frame.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        # The CPU plugin may compute in fp16 even for an f32 model (seen on ARM);
        # the /255 scaling error would be ~255x larger than these tolerances.
        for et, tol in ((np.float32, 1e-3), (np.float16, 1e-3)):
            out, side = self._run_prepared(self._identity([1, 3, 4, 4], et), frame)
            self.assertEqual((out.dtype, side), (np.float32, 4), et)
            np.testing.assert_allclose(out, want, atol=tol)

    def test_detect_end_to_end(self):
        path = self._save_anchor_free(320)
        self.assertEqual(detectors.resolve("auto", path), ovdet.OpenVinoDetector)
        det = detectors.create("openvino", path)
        self.assertEqual((det.device, det.input_size, det._mode), ("CPU", 320, "anchor_free"))
        res = det.detect(np.zeros((640, 640, 3), np.uint8))
        self.assertEqual((res[0]["objectType"], res[0]["label"]), ("person", "person"))
        # model xyxy (90,45,110,55) at 320 -> (180,90,220,110) at 640
        self.assertEqual([round(v, 3) for v in res[0]["box"]], [180.0, 90.0, 220.0, 110.0])

    def test_dynamic_input_pinned_to_640(self):
        det = ovdet.OpenVinoDetector(self._save_anchor_free(dynamic=True))
        self.assertEqual(det.input_size, 640)
        self.assertEqual(len(det.detect(np.zeros((640, 640, 3), np.uint8))), 1)

    def test_bad_device_falls_back_to_cpu(self):
        os.environ["AIPORT_OV_DEVICE"] = "NO_SUCH_DEVICE"
        with self.assertLogs("aiport-detector", "ERROR"):
            det = ovdet.OpenVinoDetector(self._save_anchor_free())
        self.assertEqual(det.device, "CPU")

    def test_compile_cache_written(self):
        cache = os.path.join(self.tmp, "cache")
        os.environ["AIPORT_OV_CACHE_DIR"] = cache
        ovdet.OpenVinoDetector(self._save_anchor_free())
        self.assertTrue(os.listdir(cache))


if __name__ == "__main__":
    unittest.main()
