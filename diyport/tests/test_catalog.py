# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 The DIY-Port project
"""The settings catalog: validation and the module/feature rows."""
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from diyport.core import catalog


class TestValidate(unittest.TestCase):
    def test_bool(self):
        self.assertEqual(catalog.validate("AIPORT_MOTION_GATE", "on"), ("1", ""))
        self.assertEqual(catalog.validate("AIPORT_MOTION_GATE", "off"), ("0", ""))
        self.assertEqual(catalog.validate("AIPORT_MOTION_GATE", True), ("1", ""))
        self.assertTrue(catalog.validate("AIPORT_MOTION_GATE", "maybe")[1])

    def test_int_and_float(self):
        self.assertEqual(catalog.validate("AIPORT_DETECT_SIZE", "1280"), ("1280", ""))
        self.assertTrue(catalog.validate("AIPORT_DETECT_SIZE", "4097")[1])
        self.assertTrue(catalog.validate("AIPORT_DETECT_SIZE", "12.5")[1])
        self.assertEqual(catalog.validate("AIPORT_FACE_THRESH", "0.5"), ("0.5", ""))
        self.assertTrue(catalog.validate("AIPORT_FACE_THRESH", "nan")[1])
        self.assertTrue(catalog.validate("AIPORT_FACE_THRESH", "2")[1])

    def test_select(self):
        self.assertEqual(catalog.validate("AIPORT_FACE", "auto"), ("auto", ""))
        self.assertEqual(catalog.validate("AIPORT_FACE", "0"), ("0", ""))
        self.assertTrue(catalog.validate("AIPORT_FACE", "sometimes")[1])
        self.assertEqual(catalog.validate("AIPORT_HWDEC", "rkmpp"), ("rkmpp", ""))
        self.assertTrue(catalog.validate("AIPORT_HWDEC", "vaapi")[1])
        self.assertEqual(catalog.validate("AIPORT_ORT_PROVIDER", "coreml"), ("coreml", ""))
        self.assertTrue(catalog.validate("AIPORT_ORT_PROVIDER",
                                         "CPUExecutionProvider")[1])
        self.assertEqual(catalog.validate("AIPORT_COREML_UNITS", "ane"), ("ane", ""))
        self.assertEqual(catalog.validate("AIPORT_OV_DEVICE", "auto"), ("auto", ""))
        self.assertEqual(catalog.validate("AIPORT_ONVIF_AUDIO_SHARE", "off"), ("off", ""))
        self.assertTrue(catalog.validate("AIPORT_ONVIF_AUDIO_SHARE", "1")[1])
        self.assertEqual(catalog.validate("AIPORT_ONVIF_OPUS", "on"), ("on", ""))
        self.assertEqual(catalog.validate("AIPORT_ONVIF_OPUS_RATE", "16000"),
                         ("16000", ""))
        self.assertTrue(catalog.validate("AIPORT_ONVIF_OPUS_RATE", "1234")[1])

    def test_text_path_and_csv(self):
        self.assertEqual(catalog.validate("AIPORT_ONVIF_MODE", "copy,D=transcode"),
                         ("copy,D=transcode", ""))
        self.assertEqual(catalog.validate("AIPORT_MODEL_PATH", "/models/y.onnx"),
                         ("/models/y.onnx", ""))
        self.assertTrue(catalog.validate("AIPORT_MODEL_PATH", "/models/a#b")[1])
        self.assertEqual(catalog.validate("AIPORT_CAMERA_CLOCK", "cam-1,cam-2")[1], "")
        self.assertEqual(catalog.validate("AIPORT_ONVIF_AUDIO_OFF", "cam-1,cam-2")[1], "")
        self.assertEqual(catalog.validate("AIPORT_ONVIF_CAMERA_TIMESTAMPS", "1")[1], "")

    def test_removed_keys_are_unknown(self):
        for key in ("AIPORT_FILTERS", "AIPORT_ONVIF_TRANSCODE",
                    "AIPORT_ONVIF_SUBPROCESS"):
            self.assertTrue(catalog.validate(key, "1")[1], key)

    def test_unknown_and_clear(self):
        self.assertTrue(catalog.validate("AIPORT_NOT_REAL", "1")[1])
        self.assertEqual(catalog.validate("AIPORT_DETECT_SIZE", None), ("", ""))


class TestModules(unittest.TestCase):
    def by_id(self, rows):
        return {row["id"]: row for row in rows}

    def test_defaults_are_on(self):
        rows = self.by_id(catalog.describe_modules({}))
        self.assertTrue(rows["detector"]["on"])
        self.assertEqual(rows["detector"]["enable"]["value"], "auto")
        self.assertEqual(rows["detector"]["enable"]["label"], "Object detection")
        self.assertTrue(rows["faces"]["on"])
        self.assertEqual(rows["faces"]["enable"]["value"], "auto")
        self.assertNotEqual(rows["faces"]["enable"].get("label"), "AIPORT_FACE")
        self.assertTrue(rows["lpr"]["on"])
        self.assertTrue(rows["motion"]["on"])
        self.assertTrue(rows["video"]["on"])

    def test_off_values(self):
        rows = self.by_id(catalog.describe_modules({
            "AIPORT_FACE": "0", "AIPORT_LPR": "0",
            "AIPORT_MOTION_GATE": "0", "AIPORT_DETECTOR": "none",
            "AIPORT_HWDEC": "none",
        }))
        self.assertFalse(rows["faces"]["on"])
        self.assertEqual(rows["faces"]["enable"]["value"], "0")
        self.assertFalse(rows["lpr"]["on"])
        self.assertFalse(rows["motion"]["on"])
        self.assertFalse(rows["detector"]["on"])
        self.assertFalse(rows["detector"]["ready"])
        self.assertFalse(rows["video"]["on"])

    def test_detector_model_is_ready(self):
        rows = self.by_id(catalog.describe_modules({"AIPORT_MODEL_PATH": "/m/x.rknn"}))
        self.assertTrue(rows["detector"]["ready"])

    def test_every_enable_key_validates(self):
        for module in catalog.MODULES:
            control = module["enable"]
            key = control.get("key")
            if not key:
                continue
            self.assertIn(key, catalog.SETTINGS, module["id"])
            value = control.get("default") or (control.get("choices") or ["1"])[0]
            self.assertEqual(catalog.validate(key, value)[1], "", key)


if __name__ == "__main__":
    unittest.main()
