import unittest
from unittest import mock

from app.server import make_parser


class VoiceOptionTests(unittest.TestCase):
    def test_conversion_to_the_actor_is_on_unless_turned_off(self):
        self.assertTrue(make_parser().parse_args([]).convert_to_actor)
        self.assertFalse(make_parser().parse_args(["--no-convert-to-actor"]).convert_to_actor)

    def test_the_voice_choice_defaults_to_the_voice_clis_own(self):
        self.assertIsNone(make_parser().parse_args([]).voices)
        for voices in ("actors", "designed"):
            self.assertEqual(make_parser().parse_args(["--voices", voices]).voices, voices)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            make_parser().parse_args(["--voices", "cloned"])


if __name__ == "__main__":
    unittest.main()
