"""Fast Nano Studio tests; stub JSONL engine only, never downloads model weights."""
from __future__ import annotations

import asyncio
import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from textual.widgets import DataTable, Input, ProgressBar, Select, TextArea

from cohere_nano_fast.studio_instruments import Speedometer, gauge_scale, speed_label
from cohere_nano_fast.tui import AudioPicker, LiveProgress, NanoStudio, Result, device_summary, export_result, make_srt, result_words


STUB = '''#!/usr/bin/env python3
import json, sys, time
for line in sys.stdin:
    job = json.loads(line)
    if job['audio'].endswith('slow.wav'):
        time.sleep(30)
    if job['audio'].endswith('error.wav'):
        print(json.dumps({'error': 'test engine error'}), flush=True)
        continue
    print(json.dumps({'input':job['audio'], 'text':'Test recording.', 'audio_seconds':2.0,
      'audio_chunks':1, 'device':'cpu', 'inference_s':0.25, 'load_s':0.5,
      'chunks':[{'text':'Test','timestamp':[0,0.5]},{'text':'recording.','timestamp':[0.6,1.8]}]}), flush=True)
'''

# Explicitly synthetic test engine, only used by automated tests. Each chunk is
# delayed to let the pilot inspect the intermediate UI states.
PROGRESS_STUB = r'''#!/usr/bin/env python3
import json,sys,time
if '--help' in sys.argv:
    print('--progress nano-progress-v1'); sys.exit(0)
assert '--progress' in sys.argv
def send(phase, **kwargs):
    print('NANO_PROGRESS '+json.dumps(dict(protocol='nano-progress-v1',phase=phase,**kwargs)), file=sys.stderr, flush=True)
send('load'); send('ready',load_s=.01)
for line in sys.stdin:
    job=json.loads(line); rid=job['progress_id']; start=time.monotonic()
    common={'request_id':rid,'chunk_count':3,'audio_total_s':9.,'audio_processed_s':0.}
    send('audio_ready',native_elapsed_s=time.monotonic()-start,chunk_index=0,**common)
    parts=[]
    for i in range(1,4):
        params={**common,'chunk_index':i,'chunk_start_s':3.*(i-1),'chunk_end_s':3.*i,'audio_processed_s':3.*(i-1)}
        send('decoder',native_elapsed_s=time.monotonic()-start,**params)
        time.sleep(.12)
        part=f'Segment {i}.'; parts.append(part)
        send('chunk_ready',native_elapsed_s=time.monotonic()-start,text=part,**{**params,'audio_processed_s':3.*i})
        time.sleep(.30)
    send('alignment',native_elapsed_s=time.monotonic()-start,**{**params,'audio_processed_s':9.})
    time.sleep(.1)
    print(json.dumps({'text':'FINAL '+ ' '.join(parts),'input':job['audio'],'audio_seconds':9.,'audio_chunks':3,
      'inference_s':time.monotonic()-start,'chunks':[],'device':'cpu'}),flush=True)
''' 

class ProgressStateTests(unittest.TestCase):
    def test_stale_and_duplicate_events_and_eta(self):
        live=LiveProgress('new','en','boundary')
        def event(i, seconds, native, request='new'):
            return dict(phase='chunk_ready',request_id=request,chunk_index=i,chunk_count=3,
                        audio_total_s=9.,audio_processed_s=seconds,native_elapsed_s=native,text=f'Chunk {i}')
        self.assertFalse(live.accept(event(1,3.,1.,'old'),2.))
        self.assertTrue(live.accept(event(1,3.,1.),2.))
        self.assertFalse(live.accept(event(1,3.,1.),2.))
        self.assertIsNone(live.decode_eta)
        self.assertTrue(live.accept(event(2,6.,2.),3.))
        self.assertAlmostEqual(live.engine_rate,3.)
        self.assertAlmostEqual(live.wall_rate,2.)
        self.assertAlmostEqual(live.decode_eta,1.)
        self.assertEqual(live.partial_text,'Chunk 1 Chunk 2')
        self.assertFalse(live.accept(event(3,12.,3.),4.))
        self.assertTrue(live.accept(event(3,9.,3.),4.))
        self.assertIsNone(live.decode_eta)


class GaugeTests(unittest.TestCase):
    def test_range_and_labels(self):
        for invalid in (0., -1., math.nan, math.inf):
            self.assertEqual(speed_label(invalid), "—")
            self.assertEqual(gauge_scale(invalid), 400.)
        self.assertEqual(gauge_scale(400.), 400.)
        self.assertEqual(gauge_scale(400.01), 800.)
        self.assertEqual(gauge_scale(1733.), 3200.)
        self.assertEqual(gauge_scale(sys.float_info.max), sys.float_info.max)
        self.assertEqual(speed_label(200.), "200.0×")
        self.assertLess(len(speed_label(sys.float_info.max)), 12)


class DeviceTests(unittest.TestCase):
    def test_reports_requested_effective_and_legacy(self):
        self.assertEqual(device_summary({"device": "cuda"}), ("Requested: cuda · effective backend unreported", False))
        self.assertEqual(device_summary({"device": "cuda", "effective_device":"cpu"}),
                         ("Requested: cuda · effective: cpu (fallback)", True))
        self.assertFalse(device_summary({"device":"cuda","effective_device":"cuda"})[1])
        self.assertFalse(device_summary({"device":"auto","effective_device":"cuda"})[1])


class ExportTests(unittest.TestCase):
    def test_exports_and_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            payload = {'text': 'test audio.', 'audio_seconds': 2., 'inference_s': 0.25,
                       'chunks': [{'text': 'test', 'timestamp': [0, 0.5]},
                                  {'text': 'audio.', 'timestamp': [0.6, 1.8]},
                                  {'text': 'invalid', 'timestamp': [-1, 1]}]}
            res = Result(payload, 0.3, False)
            self.assertEqual(res.rtf, 8.)
            self.assertEqual(len(result_words(payload)), 2)
            self.assertIn('00:00:00,000 --> 00:00:01,800', make_srt(result_words(payload)))
            self.assertEqual(export_result(res, path/'a.txt', 'txt').name, 'a.txt')
            self.assertEqual(export_result(res, path/'a.txt', 'txt').name, 'a-2.txt')
            self.assertIn('test audio.', (path/'a.txt').read_text())
            self.assertIn('brainstorm', export_result(res, path/'a.md', 'md', 'brainstorm').read_text())
            with self.assertRaises(ValueError):
                make_srt([])


class StudioTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.binary = self.root/'build/nano/nano'
        self.binary.parent.mkdir(parents=True)
        self.binary.write_text(STUB)
        self.binary.chmod(0o755)
        self.model = self.root/'models/cohere-transcribe-2.0-nano'
        self.model.mkdir(parents=True)
        (self.model/'config.json').write_text('{}')
        (self.model/'model.safetensors').touch()
        for name in ('test.wav', 'slow.wav', 'error.wav'):
            (self.root/name).touch()

    async def wait(self, app, pilot):
        async with asyncio.timeout(5):
            while app.busy:
                await pilot.pause(.05)

    async def test_studio_workflow(self):
        app = NanoStudio(self.root, self.root/'test.wav', 'cpu')
        async with app.run_test(size=(132, 44)) as pilot:
            await pilot.pause(.1)
            app.action_browse()
            await pilot.pause(.1)
            self.assertIsInstance(app.screen, AudioPicker)
            app.screen.action_cancel()
            await pilot.pause(.1)
            await pilot.press('ctrl+r')
            await self.wait(app, pilot)
            self.assertEqual(app.status, 'COMPLETE')
            self.assertEqual(app.query_one('#transcript', TextArea).text, 'Test recording.')
            self.assertEqual(app.query_one('#word-table', DataTable).row_count, 2)
            self.assertFalse(app.progress_supported)  # old binary, no live endpoint
            self.assertFalse(app.result.warm)
            pid = app.proc.pid
            app.action_transcribe()
            await self.wait(app, pilot)
            self.assertTrue(app.result.warm)
            self.assertEqual(app.proc.pid, pid)
            app.query_one('#export-format', Select).value = 'srt'
            app.action_export()
            self.assertTrue((self.root/'outputs/tui/test.srt').is_file())
            app.query_one('#audio', Input).value = str(self.root/'slow.wav')
            app.action_transcribe()
            await pilot.pause(.1)
            self.assertTrue(app.busy)
            await app.action_cancel_job()
            await self.wait(app, pilot)
            self.assertEqual(app.status, 'STOPPED')
            self.assertIsNone(app.proc)
            app.query_one('#audio', Input).value = str(self.root/'error.wav')
            app.action_transcribe()
            await self.wait(app, pilot)
            self.assertEqual(app.status, 'ERROR')
            self.assertIsNone(app.proc)
            app.query_one('#audio', Input).value = str(self.root/'missing.wav')
            app.action_transcribe()
            self.assertEqual(app.status, 'CHECK INPUT')

    async def test_progress_stream_and_final_reconcile(self):
        self.binary.write_text(PROGRESS_STUB)
        app=NanoStudio(self.root,self.root/'test.wav','cpu')
        async with app.run_test(size=(80,24)) as pilot:
            await pilot.pause(.1)
            app.action_transcribe()
            async with asyncio.timeout(5):
                while app.query_one('#transcript', TextArea).text != 'Segment 1.':
                    await asyncio.sleep(.02)
            self.assertTrue(app.busy)
            self.assertTrue(app.progress_supported)
            self.assertEqual(app.query_one('#transcript',TextArea).text,'Segment 1.')
            self.assertAlmostEqual(app.query_one('#progress',ProgressBar).progress,3.)
            self.assertIsNone(app.live.decode_eta)
            self.assertTrue(app.query_one('#do-export').disabled)
            async with asyncio.timeout(5):
                while app.query_one('#transcript', TextArea).text != 'Segment 1. Segment 2.':
                    await asyncio.sleep(.02)
            self.assertEqual(app.query_one('#transcript',TextArea).text,'Segment 1. Segment 2.')
            self.assertIsNotNone(app.live.decode_eta)
            await self.wait(app,pilot)
            self.assertEqual(app.query_one('#transcript',TextArea).text,'FINAL Segment 1. Segment 2. Segment 3.')
            self.assertEqual(app.live.processed,app.live.total)
            self.assertEqual(app.live.phase,'complete')
            self.assertFalse(app.query_one('#do-export').disabled)
            # Settings can be hidden for compact transcript viewing and restored.
            app.action_focus_results()
            self.assertTrue(app.screen.has_class('focus-view'))
            app.action_focus_results()
            self.assertFalse(app.screen.has_class('focus-view'))
            await app.action_unload()
            self.assertIsNone(app.proc)

    async def test_palettes_and_compact_control(self):
        app = NanoStudio(self.root, self.root/'test.wav', 'cpu')
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause(.05)
            dial = app.query_one("#tach", Speedometer)
            self.assertIn("ENGINE —", dial.render().plain)
            self.assertIn("WALL —", dial.render().plain)
            for palette in ("matrix", "chatgpt-dark", "tokyo-night"):
                await pilot.press("ctrl+t")
                self.assertEqual(app.theme, "nano-" + palette)
            await pilot.click("#theme-control")
            self.assertEqual(app.theme, "nano-matrix")
            app.action_browse()
            await pilot.pause(.05)
            await pilot.press("ctrl+t")
            self.assertIsInstance(app.screen, AudioPicker)
            await pilot.press("escape")
            await pilot.pause(.05)
            self.assertEqual(app.theme, "nano-matrix")
            # One-column live view at 80x24 must preserve an accessible Stop.
            app.query_one("#audio", Input).value = str(self.root/"slow.wav")
            app.action_transcribe()
            await pilot.pause(.12)
            self.assertFalse(app.query_one("#controls").display)
            self.assertTrue(app.query_one("#compact-stop").display)
            self.assertGreaterEqual(app.query_one("#transcript").size.height, 3)
            await pilot.click("#compact-stop")
            await self.wait(app, pilot)
            self.assertEqual(app.status, "STOPPED")
            self.assertTrue(app.query_one("#controls").display)

    async def test_burst_preserves_all_chunks_one_frame(self):
        app = NanoStudio(self.root, self.root/'test.wav', 'cpu')
        async with app.run_test(size=(80, 24)):
            # Controlled synthetic protocol burst, without a clock or subprocess.
            app.busy = True
            app.started_at = time.monotonic() - 2
            app.progress_supported = True
            app.live = LiveProgress("burst", "ja", "none")
            area = app.query_one("#transcript", TextArea)
            with patch.object(app, "refresh_dashboard", wraps=app.refresh_dashboard) as redraw:
                for i in range(1, 1001):
                    accepted = app.apply_progress(dict(
                        protocol="nano-progress-v1", phase="chunk_ready", request_id="burst",
                        chunk_count=1001, chunk_index=i, audio_total_s=1001,
                        audio_processed_s=i, native_elapsed_s=i/200, text="字",
                    ))
                    self.assertTrue(accepted)
                self.assertEqual(redraw.call_count, 0)
                app.tick()
                self.assertEqual(redraw.call_count, 1)
                self.assertEqual(area.text, "字"*1000)
                self.assertAlmostEqual(app.query_one("#tach", Speedometer).engine, 200.)
                self.assertTrue(app.apply_progress(dict(
                    protocol="nano-progress-v1", phase="chunk_ready", request_id="burst",
                    chunk_count=1001, chunk_index=1001, audio_total_s=1001,
                    audio_processed_s=1001, native_elapsed_s=5.1, text="末",
                )))
                app.tick()
                self.assertEqual(area.text, "字"*1000 + "末")
            app.busy = False

    async def test_stop_wins_over_already_buffered_final(self):
        app = NanoStudio(self.root, self.root/'test.wav', 'cpu')
        buffered, deliver = asyncio.Event(), asyncio.Event()

        async def read_final():
            buffered.set()
            await deliver.wait()
            return json.dumps({"text":"must not publish", "audio_seconds":1.}).encode()

        fake = SimpleNamespace(returncode=0, stdin=SimpleNamespace(write=Mock(), drain=AsyncMock()),
                               stdout=SimpleNamespace(readline=read_final))

        async def warm_engine(config):
            app.proc = fake
            return True

        async with app.run_test(size=(80, 24)) as pilot:
            with patch.object(app, "ensure_engine", warm_engine):
                app.action_transcribe()
                await asyncio.wait_for(buffered.wait(), 2)
                await app.action_cancel_job()
                deliver.set()
                await self.wait(app, pilot)
            self.assertEqual(app.status, "STOPPED")
            self.assertIsNone(app.result)
            self.assertIsNone(app.proc)
            self.assertNotIn("must not publish", app.query_one("#transcript", TextArea).text)
            self.assertTrue(app.query_one("#do-export").disabled)
            app.action_export()
            self.assertFalse((self.root/"outputs/tui").exists())

    async def test_resize_and_quit_running(self):
        app = NanoStudio(self.root, self.root/'slow.wav', 'cpu')
        async with app.run_test(size=(80, 30)) as pilot:
            await pilot.pause(.1)
            self.assertTrue(app.screen.has_class('compact'))
            app.action_transcribe()
            await pilot.pause(.1)
            await app.action_quit_studio()
            self.assertIsNone(app.proc)

if __name__ == '__main__':
    unittest.main()
