import unittest
from unittest import mock

from app import server


class VoiceOptionTests(unittest.TestCase):
    def test_reference_cleaning_can_be_disabled(self):
        self.assertFalse(server.make_parser().parse_args(["--no-clean-references"]).clean_references)

    def test_conversion_to_the_actor_can_be_enabled(self):
        self.assertTrue(server.make_parser().parse_args(["--convert-to-actor"]).convert_to_actor)
        self.assertFalse(server.make_parser().parse_args(["--no-convert-to-actor"]).convert_to_actor)

    def test_voice_choice_accepts_actors_or_designed(self):
        for voices in ("actors", "designed"):
            self.assertEqual(server.make_parser().parse_args(["--voices", voices]).voices, voices)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            server.make_parser().parse_args(["--voices", "cloned"])

    def test_main_passes_the_default_and_overridden_voice_options_to_local_stages(self):
        actors = ("--clean-references", "--voices", "actors")
        egyptian = ("--convert-to-actor", "--voices", "designed")
        cases = [
            ([], actors, egyptian),
            (["--voices", "actors"], actors, ("--convert-to-actor", "--voices", "actors")),
            (["--voices", "designed"], ("--clean-references", "--voices", "designed"), egyptian),
            (["--clean-references"], actors, ("--clean-references", *egyptian)),
            (["--no-clean-references"], ("--voices", "actors"), egyptian),
            (["--convert-to-actor"], ("--clean-references", "--convert-to-actor", "--voices", "actors"),
             egyptian),
            (["--no-convert-to-actor"], actors, ("--voices", "designed")),
        ]
        for flags, shared, egyptian_options in cases:
            with self.subTest(flags=flags), mock.patch("sys.argv", ["server", *flags]), \
                    mock.patch.object(server, "gender_readiness", return_value=None), \
                    mock.patch.object(server.subprocess, "run"), \
                    mock.patch.object(server, "IntakeServer") as intake, \
                    mock.patch("builtins.print"):
                server.main()
                stages = intake.call_args.kwargs["dub_stages"]
                self.assertEqual(stages.voice_options, shared)
                for dialect in ("palestinian", "saudi"):
                    self.assertEqual(stages.voice_options_for(dialect), shared)
                self.assertEqual(stages.voice_options_for("egyptian"), egyptian_options)


if __name__ == "__main__":
    unittest.main()
