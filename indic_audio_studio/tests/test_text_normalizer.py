import unittest

from engine.text_normalizer import chunk_scene_lines, normalize_text


class TextNormalizerTests(unittest.TestCase):
    def test_expands_ascii_and_devanagari_numerals_from_zero_to_fifty_nine(self) -> None:
        self.assertEqual(
            normalize_text("0 बार और ११ बार", profile_name="conversation"),
            "शून्य बार और ग्यारह बार",
        )

    def test_profile_dictionary_overrides_and_dash_normalization(self) -> None:
        self.assertEqual(
            normalize_text(
                "इस ख़ामोशी में 2 पल — तेरा ख़्वाब…",
                profile_name="whisper_shayari",
            ),
            "इस खामोशी में दो पल, तेरा ख्वाब,",
        )

    def test_multiline_input_chunks_blank_lines(self) -> None:
        self.assertEqual(chunk_scene_lines("पहली पंक्ति\n\nदूसरी पंक्ति\r\n"), ["पहली पंक्ति", "दूसरी पंक्ति"])


if __name__ == "__main__":
    unittest.main()
