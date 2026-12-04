import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from hpc.pipeline import main, make_config


class PipelineTests(unittest.TestCase):
    def test_mapping(self):
        for n in (3, 4):
            hosts = [f'cpu{i}' for i in range(n)]
            c = make_config(hosts, 'scienceqa_smolvlm')
            self.assertEqual([s['ip'] for s in c['stages']], hosts)
            self.assertEqual([s['stage_id'] for s in c['stages']], list(range(n)))
            self.assertEqual(c['micro_batch_size'] * c['num_microbatches'], 32)
        for hosts in ([], ['a', 'b'], ['a', 'a', 'b']):
            with self.assertRaises(ValueError):
                make_config(hosts, 'malaria_mobilenet')

    def launch(self, root, fail=False):
        env = dict(SLURM_JOB_ID='123', SLURM_JOB_NODELIST='cpu[0-2]',
                   SLURM_CPUS_PER_TASK='2', RESULTS_DIR=root, RUN_ID='test run')
        with patch.dict(os.environ, env, clear=True), patch.object(sys, 'argv', ['pipeline', '--limit', '256']), \
             patch('subprocess.check_output', return_value='cpu0\ncpu1\ncpu2\n'), \
             patch('subprocess.run') as run:
            if fail:
                run.side_effect = [None, subprocess.CalledProcessError(1, 'srun')]
                with self.assertRaises(subprocess.CalledProcessError):
                    main()
                self.assertEqual(run.call_count, 2)
            else:
                main()
                commands = [c.args[0] for c in run.call_args_list]
                self.assertEqual([c[-2] for c in commands], ['preflight', 'train', 'infer'])
                self.assertTrue(all('--mpi=none' in c and '--ntasks=3' in c for c in commands))
                self.assertEqual(commands[0][-1], str(Path(root).resolve() / 'test run'))
                with self.assertRaises(FileExistsError):
                    main()
                manifest = json.loads((Path(root) / 'test run/launch.json').read_text())
                self.assertIn('256', manifest['stage_args'])

    def test_sequence_and_collision(self):
        with tempfile.TemporaryDirectory(prefix='pipeline space ') as root:
            self.launch(root)

    def test_failure_stops_inference(self):
        with tempfile.TemporaryDirectory() as root:
            self.launch(root, fail=True)


if __name__ == '__main__':
    unittest.main()
