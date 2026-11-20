"""Policy configuration and backward-compatible feature identities."""

import os
import unittest
from unittest.mock import patch

from embed.preprocessing import PreprocessingPolicy


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        from embed.config import load_settings

        self.load_settings = load_settings

    def test_default_preserves_existing_policy_and_model_identity(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = self.load_settings()
        self.assertEqual(settings.preprocessing, PreprocessingPolicy.SMALL_288)
        self.assertEqual(settings.preprocessing.resize_size, 288)
        self.assertEqual(
            settings.preprocessing.identifier,
            "exif-white-firstframe-short288-imagenet-v1",
        )

    def test_square_choices_have_fixed_shapes_and_distinct_ids(self):
        identifiers = set()
        for policy, size in (
            ("small_288", 288),
            ("square_288", (288, 288)),
            ("square_320", (320, 320)),
        ):
            with (
                self.subTest(policy=policy),
                patch.dict(os.environ, {"TRUEHERO_PREPROCESSING": policy}),
            ):
                settings = self.load_settings()
                self.assertEqual(settings.preprocessing.resize_size, size)
                identifiers.add(settings.preprocessing.identifier)
        self.assertEqual(len(identifiers), 3)

    def test_unknown_policy_fails_instead_of_silently_falling_back(self):
        with patch.dict(os.environ, {"TRUEHERO_PREPROCESSING": "square_999"}):
            with self.assertRaisesRegex(
                ValueError, "TRUEHERO_PREPROCESSING must be one of"
            ):
                self.load_settings()
