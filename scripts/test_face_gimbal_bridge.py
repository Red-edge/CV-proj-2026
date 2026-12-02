#!/usr/bin/env python3
"""Software-only bridge tests; no camera, CAN, RKNN or external network needed."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import face_gimbal_bridge as bridge


def frame(frame_id=1, stamp=10_000_000_000, faces=None):
    return {'width': 720, 'height': 540, 'frame_id': frame_id, 'capture_monotonic_ns': stamp,
            'faces': [face(300, 200, 420, 340)] if faces is None else faces}


def face(x1, y1, x2, y2, confidence=.9):
    return {'bbox': [x1, y1, x2, y2], 'confidence': confidence}


class Response(io.StringIO):
    pass


class FakeOpener:
    def __init__(self, frames):
        self.frames = iter(frames)

    def open(self, *_args, **_kwargs):
        value = next(self.frames)
        if isinstance(value, Exception):
            raise value
        return Response(json.dumps(value))


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.demo = self.root/'reference.json'
        self.demo.write_text(json.dumps({'source': 'demo', 'prerecorded': True,
            'video': {'width': 720, 'height': 540, 'reported_fps': 60.5},
            'results': [{'source': 'demo', 'prerecorded': True, 'video_frame_index': i, 'faces': [face(300, 200, 420, 340)]}
                        for i in range(3)]}), encoding='utf-8')

    def tearDown(self):
        self.directory.cleanup()

    def test_source_selector_requires_progress_and_faces(self):
        source, reason, _ = bridge.select_source('auto', real=False, base_url='http://127.0.0.1', demo_results=self.demo,
            samples=2, interval=0, opener=FakeOpener([frame(), frame(2, 10_016_000_000)]))
        self.assertEqual((source, reason), ('camera', 'live_face_present'))
        for samples in ([frame(faces=[]), frame(2, 10_016_000_000, faces=[])],
                        [frame(), frame()], [OSError('offline'), OSError('offline')]):
            source, _, _ = bridge.select_source('auto', real=False, base_url='http://127.0.0.1', demo_results=self.demo,
                samples=2, interval=0, opener=FakeOpener(samples))
            self.assertEqual(source, 'demo')

    def test_hardware_cannot_use_auto_or_demo(self):
        for source in ('auto', 'demo'):
            with self.assertRaises(ValueError):
                bridge.select_source(source, real=True, base_url='http://127.0.0.1', demo_results=self.demo)

    def test_validated_box_controls_center_not_untrusted_center_field(self):
        value = frame()
        value['faces'][0]['center_xy'] = [1e20, -1e20]
        line, metadata = bridge.line_for_target('camera', value, bridge.TargetSelector(), 10.03)
        self.assertEqual(metadata['cx'], 360.)
        self.assertEqual(metadata['cy'], 270.)
        self.assertAlmostEqual(metadata['capture_age_ms'], 30.)
        self.assertEqual(line.split()[0], 'camera')
        self.assertEqual(line.split()[-1], '1')

    def test_bad_faces_are_not_targets(self):
        invalid = [face(-1, 0, 100, 100), face(0, 0, 0, 100), face(0, 0, 100, 100, float('nan')),
                   face(0, 0, 100, float('inf')), face(0, 0, 100, 100, .1)]
        self.assertEqual(bridge.valid_faces(frame(faces=invalid)), [])

    def test_demo_cannot_be_relabelled_as_live(self):
        value = frame()
        value['source'] = 'demo'
        value['prerecorded'] = True
        with self.assertRaises(ValueError):
            bridge.line_for_target('camera', value, bridge.TargetSelector(), 10.)
        line, metadata = bridge.line_for_target('demo', value, bridge.TargetSelector(), 10., demo_index=2)
        self.assertEqual(line.split()[0], 'demo')
        self.assertEqual(metadata['frame_id'], 2)

    def test_live_age_comes_from_capture_and_checks_clock_scope(self):
        selector = bridge.TargetSelector()
        _, first = bridge.line_for_target('camera', frame(), selector, 10.03)
        _, repeated = bridge.line_for_target('camera', frame(), selector, 10.13)
        self.assertAlmostEqual(repeated['capture_age_ms']-first['capture_age_ms'], 100.)
        with self.assertRaises(ValueError):
            bridge.line_for_target('camera', frame(), selector, 2.)

    def test_target_association_does_not_jump_before_reacquire_window(self):
        selector = bridge.TargetSelector(maximum_jump=.1, reacquire_s=.5)
        initial = frame(faces=[face(60, 180, 180, 320)])
        other = frame(faces=[face(540, 180, 660, 320, .99)])
        self.assertIsNotNone(selector.select(initial, 0.))
        self.assertIsNone(selector.select(other, .1))
        self.assertIsNone(selector.select(frame(faces=[]), .2))
        self.assertIsNotNone(selector.select(other, .6))

    def test_sse_multiline_and_heartbeat(self):
        stream = io.BytesIO(b': heartbeat\n\ndata: {\ndata: "frame_id": 7}\n\n')
        self.assertEqual(list(bridge.iter_sse(stream)), [{'frame_id': 7}])

    def test_demo_loader_rejects_wrong_source_and_preserves_file_frames(self):
        frames, fps, _ = bridge.load_demo(self.demo)
        self.assertEqual(len(frames), 3)
        self.assertEqual(fps, 60.5)
        self.assertEqual([f['video_frame_index'] for f in frames], [0, 1, 2])
        data = json.loads(self.demo.read_text())
        data['results'][1]['source'] = 'camera'
        self.demo.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            bridge.load_demo(self.demo)

    def test_argument_guards_prevent_hardware_passthrough_and_source_overwrite(self):
        base = ['--controller', sys.executable, '--demo-results', str(self.demo)]
        for extra in (['--real'], ['--real', '--enable-motion', '--source', 'auto'],
                      ['--controller-arg=--real'], ['--loop']):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bridge.arguments(base+extra)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bridge.arguments(['--controller', sys.executable, '--demo-results', str(self.root/'inputs.jsonl'),
                              '--output-dir', str(self.root)])

    def mock_controller(self, exit_code=0, hardware=False, flood=False):
        script = self.root/'controller_mock.py'
        script.write_text('''import json,sys
hardware = %r
def row(reason='tracking'):
 print(json.dumps({'source':'demo','mode':'dry-run','hardware_output':hardware,'reason':reason,'yaw_deg_s':1.,'pitch_deg_s':-1.}),flush=True)
for _ in range(%d): row('startup')
for line in sys.stdin:
 if line.strip(): row()
row('eof_hold')
raise SystemExit(%d)
''' % (hardware, 2000 if flood else 0, exit_code), encoding='utf-8')
        return script

    def run_mock(self, **options):
        script = self.mock_controller(**options)
        args = bridge.arguments(['--source', 'demo', '--demo-results', str(self.demo), '--controller', sys.executable,
                                 '--controller-arg='+str(script), '--unpaced', '--output-dir', str(self.root/'run')])
        with contextlib.redirect_stdout(io.StringIO()):
            result = bridge.run(args)
        return result, json.loads((self.root/'run/summary.json').read_text(encoding='utf-8'))

    def test_subprocess_output_is_drained_and_eof_is_safe(self):
        code, report = self.run_mock(flood=True)
        self.assertEqual(code, 0)
        self.assertEqual(report['submitted_frames'], 3)
        self.assertEqual(report['frames_with_selected_target'], 3)
        self.assertEqual(report['controller_status_rows'], 2005)
        self.assertEqual(report['controller_last_status']['reason'], 'eof_hold')
        self.assertFalse(report['forced_controller_stop'])
        self.assertEqual(len(report['controller_tail_status']), 50)

    def test_child_failure_is_a_bridge_failure(self):
        code, report = self.run_mock(exit_code=7)
        self.assertEqual(code, 1)
        self.assertEqual(report['controller_returncode'], 7)

    def test_dryrun_rejects_claimed_hardware_output(self):
        code, report = self.run_mock(hardware=True)
        self.assertEqual(code, 1)
        self.assertTrue(report['hardware_output_observed'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
