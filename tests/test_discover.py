"""Bounded discovery: real host compiles, no accelerator dependencies."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import discover


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_device_planning_never_queries_or_compiles(self):
        with patch.object(discover, 'device_identity', side_effect=AssertionError), \
             patch.object(discover, 'measure', side_effect=AssertionError):
            for name in discover.CUDA_KNOBS:
                plan = discover.search(name, 'cuda_sm121', self.root, 0)
                self.assertEqual(len(set(plan['planned'])), 3)
                self.assertFalse(plan['ranked'])
                self.assertTrue(all(Path(p).stat().st_size for p in plan['planned']))
                self.assertEqual(plan, discover.search(name, 'cuda_sm121', self.root, 0))

    def test_pressure_defers_instead_of_caching_a_failure(self):
        with patch.object(discover, 'host_available', return_value=0):
            result = discover.search('short_conv', 'cpu', self.root, 1)
            self.assertEqual(result['deferred'], 'host memory')
        with patch.object(discover, 'host_available', return_value=12 * 1024**3), \
             patch.object(discover, 'device_identity', return_value=None):
            result = discover.search('coal4_sqrtsoftplus_router', 'cuda_sm121', self.root, 1)
            self.assertEqual(result['deferred'], 'device unavailable or busy')
        self.assertFalse(list(self.root.rglob('*.json')))

    def test_unknown_busy_and_occupied_devices_block_measurement(self):
        for row, processes in [('id, 1, GPU, 0, N/A', ''), ('id, 1, GB10, 65, N/A', ''),
                               ('id, 1, GB10, 0, N/A', '9001'), ('id, 1, GPU, 0, 120', '')]:
            with patch.object(discover.subprocess, 'check_output', side_effect=[row, processes]):
                self.assertIsNone(discover.device_identity())

    def test_real_cpu_search_resumes_one_trial_at_a_time(self):
        if discover.host_available() < 2 * 1024**3:
            self.skipTest('Host memory pressure')
        first = discover.search('short_conv', 'cpu', self.root, 1)
        self.assertEqual(len(first['ranked']), 1, first)
        second = discover.search('short_conv', 'cpu', self.root, 1)
        self.assertIn(first['ranked'][0], second['ranked'])
        self.assertEqual(len(second['ranked']), 2, second)
        self.assertGreaterEqual(second['ranked'][0]['speedup'], second['ranked'][1]['speedup'])
        self.assertTrue(all(row['candidate_us'] > 0 for row in second['ranked']))

    def test_candidate_correct_only_on_small_shape_cannot_rank(self):
        if discover.host_available() < 2 * 1024**3:
            self.skipTest('Host memory pressure')
        _, name, directory, spec = discover.bench.resolve_algorithm('short_conv')
        champion = directory / 'backends/cpu/champion.c'
        candidate = self.root / 'wrong.c'
        candidate.write_text(champion.read_text().replace('out[t * C + c] =', 'out[t * C + c] = rows > 16 ? 0 :'))
        with self.assertRaisesRegex(ValueError, 'Oracle mismatch'):
            discover.measure(name, spec, 'cpu', champion, candidate)
