"""Evidence, interaction and virtual-canvas tests for the final exam deck."""
import itertools
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import q1
import q2
from main import ANIMATION_KEY, CLEAN_KEYS, SCENES, SECTIONS, Deck, display_image, layout_bounds, run_window
from sections import load_physical
from ui import ROOT, Canvas, SceneState, letterbox


def read(path):
    return json.loads((ROOT / path).read_text())


def go(deck, name, stage=0):
    deck.switch(next(i for i, scene in enumerate(SCENES) if scene.id == name), stage)


def text_values(canvas):
    return [label for label, _ in canvas.text_boxes]


def overlap(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    smallest = min((box[2] - box[0]) * (box[3] - box[1]) for box in (a, b))
    return min(width, height) > 2 and width * height > .05 * smallest


class NavigationTests(unittest.TestCase):
    def test_scene_order_and_controls(self):
        self.assertEqual(len(SCENES), len({s.id for s in SCENES}))
        deck = Deck(offline=True)
        for key, (section, _) in SECTIONS.items():
            deck.key(key)
            self.assertEqual(deck.scene.section, section)
            self.assertEqual(deck.state.stage, 0)
        go(deck, "q2-architecture")
        deck.key("space")
        self.assertEqual(deck.state.stage, 1)
        deck.key("right")
        self.assertEqual(deck.state.stage, 2)
        deck.key("right")
        self.assertEqual(deck.scene.id, "q2-training")
        deck.key("left")
        self.assertEqual(deck.state.stage, 2)
        self.assertEqual(deck.scene.id, "q2-architecture")
        go(deck, "title")
        deck.key("left")
        self.assertEqual(deck.scene.id, "title")
        go(deck, "conclusions")
        deck.key("right")
        self.assertEqual(deck.scene.id, "conclusions")

    def test_playback_and_help_without_automatic_advance(self):
        deck = Deck(offline=True)
        go(deck, "q1-imagination")
        deck.tick(90)
        self.assertEqual(deck.scene.id, "q1-imagination")
        deck.key("p")
        deck.tick(20)
        self.assertEqual(deck.elapsed, 90)
        deck.key("r")
        self.assertEqual(deck.elapsed, 0)
        self.assertFalse(deck.paused)
        deck.key("h")
        deck.tick(2)
        self.assertEqual(deck.elapsed, 0)
        self.assertIn("Presentation controls", text_values(deck.draw()))
        deck.key("h")
        self.assertFalse(deck.help)

    def test_every_control_has_a_nonconflicting_binding(self):
        for scene in SCENES:
            keys = set(scene.controls)
            self.assertFalse(keys & (CLEAN_KEYS | SECTIONS.keys()))
            deck = Deck(offline=True)
            go(deck, scene.id)
            for key in keys:
                with self.subTest(scene=scene.id, key=key):
                    deck.key(key)
                    self.assertEqual(deck.scene.id, scene.id)
                    self.assertFalse(layout_bounds(deck.draw()))

    def test_forecast_horizon_and_grounding_controls_change_evidence(self):
        deck = Deck(offline=True)
        go(deck, "q1-forecast")
        for key, horizon in (("a", 1), ("s", 5), ("d", 15)):
            deck.key(key)
            self.assertEqual(deck.state.values["horizon"], horizon)
            self.assertFalse(deck.state.values["posterior"])
        deck.key("w")
        self.assertTrue(deck.state.values["posterior"])
        go(deck, "q2-grounding")
        for key in ("c", "m", "b"):
            deck.key(key)
        self.assertEqual(q2.live_inputs(deck.state), ("reference", "swap", "blue"))
        go(deck, "q2-navigation")
        expected = ("900 blue", "905 blue", "1100 red", "900 red")
        for name in expected:
            deck.key("t")
            self.assertEqual(deck.state.values["q2_replay"], name)

    def test_windowed_launch_fullscreen_toggle_and_exit(self):
        import pygame

        deck = Deck(offline=True)
        run_window(deck, (1280, 720), ["f", "f", "q"])
        self.assertFalse(deck.fullscreen)
        self.assertFalse(deck.running)
        self.assertFalse(pygame.display.get_init())
        deck = Deck(offline=True, fullscreen=True)
        run_window(deck, (1366, 768), ["escape"])
        self.assertFalse(deck.running)
        self.assertFalse(pygame.display.get_init())


class EvidenceTests(unittest.TestCase):
    def test_match_each_q1_scan_with_its_measured_horizon(self):
        baseline, selected = q1.load_scan_pair()
        for n, horizon in enumerate(q1.HORIZONS):
            measured, model1, model3, persistence = q1.forecast_arrays(horizon)
            self.assertEqual(measured, selected["measured_future_m"][n])
            self.assertEqual(persistence, selected["current_m"])
            for model, series in ((baseline, model1), (selected, model3)):
                errors = [abs(a - b) for a, b in zip(measured, series)]
                recorded = model["scores"][n]
                self.assertAlmostEqual(mean(errors), recorded["model_mae_m"], places=6)
                for kind, predicate in (("obstacle", lambda ray: ray < 4), ("max_range", lambda ray: ray == 4)):
                    self.assertAlmostEqual(mean(e for e, r in zip(errors, measured) if predicate(r)),
                                           recorded[f"model_{kind}_mae_m"], places=6)
        counts = read("submission/evidence/q1/fresh_metrics.json")["selected"]["combined"]["outcomes"]
        self.assertEqual((counts.get("arrival", 0), counts["collision"], counts["timeout"]), (0, 11, 9))
        baseline_posterior, selected_posterior, _ = q1.forecast_scores()
        self.assertEqual((round(baseline_posterior[1], 3), round(selected_posterior[1], 3)), (1.706, .853))
        trace = q1.load_trace(1302)
        self.assertEqual(trace[-1]["reason"], "collision")
        self.assertAlmostEqual(min(row["next_target_distance_m"] for row in trace), .01220, places=4)

    def test_educational_math(self):
        self.assertEqual(q1.twohot(3, 2, 6), (.75, .25))
        self.assertEqual(q1.twohot(6, 2, 6), (0, 1))
        self.assertAlmostEqual(q1.symlog(-100), -math.log(101))
        self.assertEqual(q1.symlog(0), 0)

    def test_q2_probe_matches_checkpoint_identities(self):
        recorded = read("presentation/assets/q2_recorded_probe.json")["results"]
        manifest = read("submission/evidence/model_manifest.json")
        for name, identity in (("selected", "q2_selected"), ("reference", "q2_baseline")):
            self.assertEqual(recorded[name]["head_sha256"], manifest[identity]["head_sha256"])
            for view, target in itertools.product(("original", "swap"), ("red", "blue")):
                row = q2.recorded_probe(name, view, target)
                self.assertTrue((ROOT / row["frame"]).is_file())
                self.assertEqual(row["threshold"], manifest[identity]["stop_probability_threshold"])
                self.assertTrue(math.isfinite(row["inference_ms"]) and row["inference_ms"] > 0)
            self.assertGreater(q2.recorded_probe(name, "original", "red")["yaw_radps"], 0)
            self.assertLess(q2.recorded_probe(name, "swap", "red")["yaw_radps"], 0)

    def test_q2_fresh_actual_counts(self):
        for name, suite, arrivals, trials in (
            ("selected", "fresh", 31, 40), ("baseline", "fresh", 26, 40),
            ("selected", "fresh-text", 1, 20), ("baseline", "fresh-text", 1, 20),
        ):
            cases = read(f"submission/evidence/q2/{name}_{suite}_results.json")
            self.assertEqual(len(cases), trials)
            self.assertEqual(sum(row["reason"] == "arrival" for row in cases), arrivals)
            if suite == "fresh":
                self.assertEqual(sum(row["reason"] == "collision" for row in cases), 0)

    def test_missing_media_and_unavailable_worker_are_explicit(self):
        c = Canvas()
        c.image(Path("/this-file-is-absent.png"), (100, 300, 850, 700))
        self.assertIn("Media unavailable", text_values(c))
        deck = Deck(offline=True)
        go(deck, "q2-grounding")
        deck.key("l")
        self.assertNotIn("q2_worker", deck.state.values)
        self.assertIn("LIVE UNAVAILABLE  ·  RECORDED", text_values(deck.draw()))
        deck.key("o")
        self.assertIn("RECORDED  ·  LOCAL CPU", text_values(deck.draw()))
        with tempfile.TemporaryDirectory() as folder, patch.object(q2, "ROOT", Path(folder)):
            deck.state.offline = False
            deck.key("l")
            self.assertIn("missing", deck.state.values["q2_worker_note"])
            self.assertIn("LIVE UNAVAILABLE  ·  RECORDED", text_values(deck.draw()))
        go(deck, "q1-forecast")
        with patch.object(q1, "load_scan_pair", side_effect=FileNotFoundError("Test missing scan")):
            self.assertIn("Local evidence unavailable", text_values(deck.draw()))

    def test_fallback_for_failed_worker_poll(self):
        class Failed:
            returncode = 1

            def poll(self):
                return 1

            def communicate(self):
                return "", "CPU worker failed"

        state = SceneState(offline=False)
        state.values["q2_worker"] = (Failed(), 0, ("selected", "original", "red"))
        q2.poll_worker(state)
        self.assertNotIn("q2_worker", state.values)
        self.assertEqual(state.values["q2_worker_note"], "CPU worker failed")

    def test_verified_physical_evidence_and_pair_counts(self):
        data = load_physical()
        report = data.report
        self.assertEqual(report["mode"], "verified_stationary_physical")
        self.assertFalse(report["motion_enabled"])
        self.assertFalse(report["q1"]["forecast_scored"])
        self.assertEqual(report["q1"]["required_hz"], 10)
        trials = report["q1"]["trials"]
        self.assertEqual(trials["off_pre"]["streams"]["raw"]["count"], 34)
        self.assertEqual(trials["on"]["streams"]["raw"]["count"], 15)
        q2 = report["q2"]
        self.assertEqual(q2["physical_controlled_frames"], 74)
        self.assertEqual(sum(p["ordered_turns"] for p in q2["paired_steering"]), 37)
        self.assertEqual(sum(p["opposite_turns"] for p in q2["paired_steering"]), 3)
        near = q2["layouts"]["D"]["prompts"]["red"]
        self.assertEqual((near["frames"], near["stop_count"]), (18, 0))

    def test_physical_offline_controls_display_recorded_views(self):
        deck = Deck(offline=True)
        deck.key("4")
        for key, label in (
            ("a", "Initial marker configurations"),
            ("s", "Raw and deskewed LiDAR point clouds"),
            ("d", "Arrival timing over each eight-second window"),
            ("m", "Upright objects with positions swapped"),
            ("n", "Farther and near red marker"),
            ("o", "Measured odometry · stationary"),
            ("e", "External phone views of the stationary Go2"),
        ):
            with self.subTest(key=key):
                deck.key(key)
                canvas = deck.draw()
                self.assertIn(label, text_values(canvas))
                self.assertFalse(layout_bounds(canvas))

    def test_mock_capture_cannot_appear_as_physical_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = Path(folder) / "physical_results_summary.json"
            summary.write_text(json.dumps({"label": "MOCK SIMULATOR INPUT", "capture": {"mode": "mock_simulator"}}))
            data = load_physical(folder)
            self.assertIsNone(data.report)
            deck = Deck(offline=True, physical=data)
            deck.key("4")
            self.assertIn("PHYSICAL VALIDATION PENDING", text_values(deck.draw()))


class LayoutTests(unittest.TestCase):
    def test_letterbox_projector_resolutions(self):
        for w, h in ((1280, 720), (1366, 768), (1920, 1080), (1920, 1200)):
            x, y, a, b = letterbox(w, h)
            self.assertLessEqual(abs(a / b - 16 / 9), .002)
            self.assertLessEqual(abs(w - (x * 2 + a)), 1)
            self.assertLessEqual(abs(h - (y * 2 + b)), 1)
            self.assertEqual(display_image(Deck(True).draw(), (w, h)).size, (w, h))
        self.assertEqual(letterbox(1920, 1200), (0, 60, 1920, 1080))

    def test_each_build_and_demo_has_safe_text_bounds(self):
        for i, scene in enumerate(SCENES):
            pairs = [(n, None) for n in range(scene.stages)]
            pairs.extend((scene.stages-1, key) for key in ANIMATION_KEY.get(scene.id, ()))
            for stage, key in pairs:
                with self.subTest(scene=scene.id, stage=stage, key=key):
                    deck = Deck(offline=True)
                    deck.switch(i, stage)
                    if key:
                        for item in key:
                            deck.key(item)
                        deck.draw()
                    deck.elapsed = 4.0
                    canvas = deck.draw()
                    self.assertFalse(layout_bounds(canvas))
                    labels = text_values(canvas)
                    self.assertNotIn("Media unavailable", labels)
                    self.assertNotIn("Local evidence unavailable", labels)
                    collisions = [(a, b) for (a, ar), (b, br) in itertools.combinations(canvas.text_boxes, 2)
                                  if overlap(ar, br)]
                    self.assertFalse(collisions, collisions)


if __name__ == "__main__":
    unittest.main()
