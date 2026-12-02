#!/usr/bin/env python3
"""Feed live face metadata or the recorded demo to cvproj_gimbal.

The adapter never opens CAN. Demo coordinates remain recorded observations;
demo replay tests ingestion and guards, not closed-loop camera convergence.
Use the controller's --simulate mode for a simulated closed-loop plant.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import threading
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def reference_results_path():
    candidates = [ROOT/'demos/reference_baseline_analysis.json',
                  ROOT.parent.parent/'demos/reference_baseline_analysis.json',
                  ROOT.parent.parent/'outputs/reference_baseline_analysis.json']
    return next((p for p in candidates if p.is_file()), candidates[1])


@dataclass(frozen=True)
class Face:
    cx: float
    cy: float
    confidence: float
    bbox: tuple[float, float, float, float]


def valid_faces(frame, minimum_confidence=.34346098):
    width, height = frame.get('width'), frame.get('height')
    if not all(finite(x) and x > 0 for x in (width, height)):
        return []
    result = []
    values = frame.get('faces', [])
    if not isinstance(values, list):
        return result
    for value in values:
        if not isinstance(value, dict):
            continue
        box, score = value.get('bbox'), value.get('confidence')
        if not isinstance(box, (tuple, list)) or len(box) != 4 or not all(finite(x) for x in box):
            continue
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            continue
        if not finite(score) or not minimum_confidence <= score <= 1:
            continue
        # The center is derived from the validated box, so inconsistent external
        # center_xy fields cannot command motion outside the observed face.
        result.append(Face((x1+x2)*.5, (y1+y2)*.5, float(score), tuple(float(x) for x in box)))
    return result


def iou(a, b):
    left, top, right, bottom = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., right-left)*max(0., bottom-top)
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union > 0 else 0.


class TargetSelector:
    """Select one geometric track; missing tracks do not jump to another face."""
    def __init__(self, minimum_confidence=.34346098, maximum_jump=.25, reacquire_s=.5):
        self.minimum_confidence = minimum_confidence
        self.maximum_jump = maximum_jump
        self.reacquire_s = reacquire_s
        self.last = None
        self.last_seen = None

    def select(self, frame, now):
        faces = valid_faces(frame, self.minimum_confidence)
        width, height = frame.get('width', 0), frame.get('height', 0)
        if not faces:
            return None
        normalized = lambda f: (f.cx/width, f.cy/height)
        if self.last is not None and now-self.last_seen < self.reacquire_s:
            previous_center, previous_box = self.last
            candidates = []
            for face in faces:
                center = normalized(face)
                distance = math.hypot(center[0]-previous_center[0], center[1]-previous_center[1])
                normalized_box = tuple(v/(width if i % 2 == 0 else height) for i, v in enumerate(face.bbox))
                overlap = iou(previous_box, normalized_box)
                if distance <= self.maximum_jump:
                    candidates.append((distance-.15*overlap-.01*face.confidence, face))
            if not candidates:
                return None
            chosen = min(candidates, key=lambda item: item[0])[1]
        else:
            def initial_score(face):
                x, y = normalized(face)
                area = (face.bbox[2]-face.bbox[0])*(face.bbox[3]-face.bbox[1])/(width*height)
                return .7*face.confidence+.2*math.sqrt(area)-.3*math.hypot(x-.5, y-.5)
            chosen = max(faces, key=initial_score)
        self.last = (normalized(chosen), tuple(v/(width if i % 2 == 0 else height) for i, v in enumerate(chosen.bbox)))
        self.last_seen = now
        return chosen


def iter_sse(stream):
    """Yield SSE JSON data events, handling comments and multiline data."""
    data = []
    for raw in stream:
        line = raw.decode('utf-8').rstrip('\r\n') if isinstance(raw, bytes) else raw.rstrip('\r\n')
        if not line:
            if data:
                value = json.loads('\n'.join(data))
                if not isinstance(value, dict):
                    raise ValueError('SSE event must contain a JSON object')
                yield value
                data = []
        elif line.startswith('data:'):
            data.append(line[5:].lstrip(' '))


def select_source(requested, *, real, base_url, demo_results, samples=3, interval=.25, opener=None):
    if real and requested != 'live':
        raise ValueError('Hardware mode requires explicit --source live; demo and auto are simulation only')
    if requested == 'demo':
        if not demo_results.is_file():
            raise FileNotFoundError(demo_results)
        return 'demo', 'explicit_demo', []
    if requested == 'live':
        return 'camera', 'explicit_live', []
    opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
    observed = []
    for index in range(samples):
        try:
            with opener.open(base_url.rstrip('/')+'/api/frame', timeout=1) as response:
                frame = json.load(response)
            if not isinstance(frame, dict):
                raise ValueError('Live frame metadata must be an object')
            if frame.get('prerecorded') or frame.get('source') == 'demo':
                raise ValueError('The live endpoint returned prerecorded metadata')
            observed.append({'frame_id': frame.get('frame_id'), 'capture_monotonic_ns': frame.get('capture_monotonic_ns'),
                             'face_present': bool(valid_faces(frame))})
        except Exception as exc:
            observed.append({'error': f'{type(exc).__name__}: {exc}'})
        if index+1 < samples:
            time.sleep(interval)
    valid = [r for r in observed if 'face_present' in r]
    progressing = any(isinstance(a.get('capture_monotonic_ns'), int) and isinstance(b.get('capture_monotonic_ns'), int)
                      and b['capture_monotonic_ns'] > a['capture_monotonic_ns'] and b.get('frame_id') != a.get('frame_id')
                      for a, b in zip(valid, valid[1:]))
    if progressing and any(row.get('face_present') for row in valid):
        return 'camera', 'live_face_present', observed
    if not demo_results.is_file():
        raise FileNotFoundError(f'No fresh live faces and reference results are missing: {demo_results}')
    return 'demo', 'no_fresh_live_faces', observed


def line_for_target(source, frame, selector, now, *, demo_index=None):
    if source not in ('camera', 'demo'):
        raise ValueError('Unknown source')
    if source == 'camera' and (frame.get('prerecorded') or frame.get('source') not in (None, 'camera', 'live_camera')):
        raise ValueError('Refusing prerecorded or unknown metadata on the camera input')
    width, height = frame.get('width'), frame.get('height')
    if not all(finite(x) and 0 < x <= 32768 for x in (width, height)):
        raise ValueError('Invalid frame size')
    frame_id = frame.get('frame_id') if demo_index is None else demo_index
    if not isinstance(frame_id, int) or isinstance(frame_id, bool) or frame_id < 0:
        raise ValueError('Invalid frame id')
    age_ms = 0.
    if source == 'camera':
        stamp = frame.get('capture_monotonic_ns')
        if not finite(stamp) or stamp <= 0:
            raise ValueError('Camera capture timestamp is missing')
        age_ms = (now-stamp/1e9)*1000
        if age_ms < -20:
            raise ValueError('Camera and adapter must use the same host monotonic clock')
        age_ms = max(0., age_ms)
    face = selector.select(frame, now)
    cx, cy, confidence = (face.cx, face.cy, face.confidence) if face else (width*.5, height*.5, 0.)
    line = f'{source} {frame_id} {int(width)} {int(height)} {cx:.8f} {cy:.8f} {confidence:.8f} {age_ms:.5f} {int(face is not None)}\n'
    metadata = {'source': source, 'frame_id': frame_id, 'width': int(width), 'height': int(height),
                'cx': cx, 'cy': cy, 'confidence': confidence, 'capture_age_ms': age_ms, 'has_target': face is not None}
    return line, metadata


def load_demo(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('source') != 'demo' or data.get('prerecorded') is not True:
        raise ValueError('Reference analysis must be explicitly tagged source=demo, prerecorded=true')
    video, records = data.get('video', {}), data.get('results', [])
    fps = video.get('reported_fps') or data.get('replay_fps')
    if not finite(fps) or not 0 < fps <= 1000 or not records:
        raise ValueError('Reference report has no valid FPS or frame results')
    width, height = video.get('width'), video.get('height')
    if not all(isinstance(x, int) and x > 0 for x in (width, height)):
        raise ValueError('Reference report has no valid frame size')
    frames = []
    for record in records:
        if record.get('source') != 'demo' or record.get('prerecorded') is not True:
            raise ValueError('Every reference result must be tagged as demo')
        frames.append({'width': width, 'height': height, 'faces': record.get('faces', []),
                       'source': 'demo', 'prerecorded': True, 'video_frame_index': record.get('video_frame_index')})
    return frames, float(fps), video


class ControllerProcess:
    """Drain both child pipes continuously and keep telemetry memory bounded."""
    def __init__(self, command, directory):
        self.command = command
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.rows = 0
        self.invalid_rows = 0
        self.first = None
        self.last = None
        self.tail = deque(maxlen=50)
        self.reasons = Counter()
        self.maximum_speed = {'yaw_deg_s': 0., 'pitch_deg_s': 0.}
        self.hardware_observed = False
        self.child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, encoding='utf-8', bufsize=1)
        self.threads = [threading.Thread(target=self._stdout, daemon=True), threading.Thread(target=self._stderr, daemon=True)]
        for thread in self.threads:
            thread.start()

    def _stdout(self):
        with (self.directory/'telemetry.jsonl').open('w', encoding='utf-8') as output:
            for line in self.child.stdout:
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError('Controller status must be an object')
                    value['event_type'] = 'controller'
                    output.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')
                    self.rows += 1
                    self.first = self.first or value
                    self.last = value
                    self.tail.append(value)
                    self.reasons[str(value.get('reason', 'unknown'))] += 1
                    self.hardware_observed |= value.get('hardware_output') is True
                    for key in self.maximum_speed:
                        if finite(value.get(key)):
                            self.maximum_speed[key] = max(self.maximum_speed[key], abs(value[key]))
                except (ValueError, TypeError):
                    self.invalid_rows += 1
                    output.write(json.dumps({'event_type': 'invalid_controller_stdout', 'line': line.rstrip()})+'\n')
                output.flush()

    def _stderr(self):
        with (self.directory/'controller_stderr.log').open('w', encoding='utf-8') as output:
            for line in self.child.stderr:
                output.write(line)
                output.flush()

    def send(self, line):
        if self.child.poll() is not None:
            raise RuntimeError(f'Controller exited early with code {self.child.returncode}')
        self.child.stdin.write(line)
        self.child.stdin.flush()

    def finish(self):
        if self.child.stdin and not self.child.stdin.closed:
            try:
                self.child.stdin.close()
            except BrokenPipeError:
                pass
        forced = False
        try:
            code = self.child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            forced = True
            self.child.terminate()
            try:
                code = self.child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.child.kill()
                code = self.child.wait()
        for thread in self.threads:
            thread.join(timeout=2)
        self.child.stdout.close()
        self.child.stderr.close()
        return code, forced


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', choices=['live', 'demo', 'auto'], default='auto')
    p.add_argument('--base-url', default='http://127.0.0.1:8088')
    p.add_argument('--demo-results', type=Path, default=reference_results_path())
    p.add_argument('--controller', type=Path, default=ROOT/'build-gimbal/cpp/cvproj_gimbal')
    p.add_argument('--controller-arg', action='append', default=[])
    p.add_argument('--real', action='store_true')
    p.add_argument('--enable-motion', action='store_true')
    p.add_argument('--seconds', type=float)
    p.add_argument('--frames', type=int)
    p.add_argument('--loop', action='store_true')
    p.add_argument('--unpaced', action='store_true', help='Offline input ingestion stress test only')
    p.add_argument('--output-dir', type=Path, default=ROOT/'outputs/face_gimbal_bridge')
    args = p.parse_args(argv)
    if args.seconds is not None and (not finite(args.seconds) or args.seconds <= 0):
        p.error('--seconds must be positive and finite')
    if args.frames is not None and args.frames <= 0:
        p.error('--frames must be positive')
    if args.loop and args.seconds is None and args.frames is None:
        p.error('--loop requires a bounded --seconds or --frames')
    if any(arg.split('=', 1)[0] in ('--real', '--enable-motion') for arg in args.controller_arg):
        p.error('Pass hardware flags to the adapter directly, not through --controller-arg')
    if args.real != args.enable_motion:
        p.error('Hardware mode requires BOTH --real and --enable-motion')
    if args.real and (args.source != 'live' or args.unpaced):
        p.error('Hardware mode requires explicit paced --source live; auto/demo are simulation only')
    if args.real and '--dry-run' in args.controller_arg:
        p.error('Conflicting real and dry-run options')
    if not args.controller.is_file():
        p.error(f'Controller executable not found: {args.controller}')
    reserved_outputs = [args.output_dir/name for name in ('summary.json', 'inputs.jsonl', 'telemetry.jsonl', 'controller_stderr.log')]
    if args.demo_results.resolve() in (path.resolve() for path in reserved_outputs):
        p.error('The reference analysis must not be overwritten by adapter output files')
    return args


def run(args):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    source, reason, observations = select_source(args.source, real=args.real, base_url=args.base_url,
                                               demo_results=args.demo_results, opener=opener)
    # Live capture timestamps are host-monotonic. Running beside face60 on the
    # RK3588 avoids pretending two computers' monotonic clocks are comparable.
    if source == 'camera' and urllib.parse.urlparse(args.base_url).hostname not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('Run the live adapter on the camera host using its loopback API URL')
    command = [str(args.controller), *args.controller_arg]
    command += ['--real', '--enable-motion'] if args.real else ['--dry-run']
    controller = ControllerProcess(command, args.output_dir)
    selector = TargetSelector()
    sent = targets = 0
    first_metadata = last_metadata = None
    started = time.monotonic()
    error = None
    interrupted = False
    stream = None
    input_log = (args.output_dir/'inputs.jsonl').open('w', encoding='utf-8')

    def submit(frame, demo_index=None):
        nonlocal sent, targets, first_metadata, last_metadata
        line, metadata = line_for_target(source, frame, selector, time.monotonic(), demo_index=demo_index)
        controller.send(line)
        metadata['submitted_elapsed_s'] = time.monotonic()-started
        if source == 'demo':
            metadata['video_frame_index'] = frame.get('video_frame_index')
        input_log.write(json.dumps(metadata, allow_nan=False)+'\n')
        input_log.flush()
        first_metadata = first_metadata or metadata
        last_metadata = metadata
        sent += 1
        targets += bool(metadata['has_target'])

    try:
        if source == 'demo':
            frames, fps, _ = load_demo(args.demo_results)
            index = 0
            while (args.frames is None or index < args.frames):
                if args.seconds is not None and index/fps >= args.seconds:
                    break
                if index >= len(frames) and not args.loop:
                    break
                if not args.unpaced:
                    delay = started+index/fps-time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                submit(frames[index % len(frames)], demo_index=index)
                index += 1
        else:
            stream = opener.open(args.base_url.rstrip('/')+'/events', timeout=1)
            for frame in iter_sse(stream):
                if args.seconds is not None and time.monotonic()-started >= args.seconds:
                    break
                if args.frames is not None and sent >= args.frames:
                    break
                submit(frame)
            else:
                raise ConnectionError('Live SSE stream ended')
    except KeyboardInterrupt:
        interrupted = True
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        if stream is not None:
            stream.close()
        # An explicit no-target sample followed by EOF stops both axes. This is
        # also attempted on live disconnect, invalid metadata or interruption.
        if last_metadata:
            try:
                w, h = last_metadata['width'], last_metadata['height']
                controller.send(f"{source} {last_metadata['frame_id']+1} {w} {h} {w/2} {h/2} 0 0 0\n")
            except Exception:
                pass
        input_log.close()
        code, forced = controller.finish()
    summary = {'source': source, 'prerecorded': source == 'demo', 'hardware_requested': args.real,
               'selection_reason': reason, 'selection_observations': observations,
               'controller_command': command, 'controller_returncode': code, 'forced_controller_stop': forced,
               'submitted_frames': sent, 'frames_with_selected_target': targets,
               'elapsed_wall_s': time.monotonic()-started, 'input_is_closed_loop_simulation': False,
               'scope': 'Adapter input replay/live ingestion. Recorded demo coordinates are not a camera-motion simulation; use cvproj_gimbal --simulate for closed-loop convergence.',
               'first_input': first_metadata, 'last_input': last_metadata,
               'controller_status_rows': controller.rows, 'invalid_controller_status_rows': controller.invalid_rows,
               'controller_first_status': controller.first, 'controller_last_status': controller.last,
               'controller_tail_status': list(controller.tail), 'reason_counts': dict(controller.reasons),
               'maximum_observed_speed': controller.maximum_speed, 'hardware_output_observed': controller.hardware_observed,
               'interrupted': interrupted, 'error': error}
    (args.output_dir/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('source', 'hardware_requested', 'submitted_frames', 'frames_with_selected_target',
                                            'controller_returncode', 'forced_controller_stop', 'error')}, ensure_ascii=False, indent=2))
    if error or code != 0 or forced or not sent or not controller.rows or controller.invalid_rows or (not args.real and controller.hardware_observed):
        return 1
    return 130 if interrupted else 0


if __name__ == '__main__':
    raise SystemExit(run(arguments()))
