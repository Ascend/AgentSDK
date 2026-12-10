"""Check the environment delivered to vLLM by the real serving entry point."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/infer/vllm/vllm_serve.sh'
ENVS_SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/base/envs.sh'


class RuntimeVersionTest(unittest.TestCase):
    def test_installed_version_detection_preserves_legacy_launches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            capture = root / 'invocation.json'
            executable = root / 'vllm'
            executable.write_text(
                f'#!{sys.executable}\n'
                'import json, os, sys\n'
                'from pathlib import Path\n'
                'Path(os.environ["CAPTURE"]).write_text(json.dumps('
                '{"version": os.getenv("VLLM_VERSION"), "args": sys.argv[1:]}))\n'
            )
            executable.chmod(0o755)
            for version in (None, '0.16.0', '0.16.1rc1.dev140', '0.11.0', '0.10.2'):
                for optimized in ('false', 'true'):
                    with self.subTest(version=version, optimized=optimized):
                        env = dict(os.environ, PATH=f'{root}:{os.environ["PATH"]}',
                                   CAPTURE=str(capture), USE_PD='0', USE_VLLM_OPT=optimized,
                                   MODEL_PATH='/models/base', SERVED_MODEL_NAME='qwen3')
                        env.pop('VLLM_VERSION', None)
                        if version is not None:
                            env['VLLM_VERSION'] = version
                        result = subprocess.run(
                            ['bash', str(SCRIPT), '--role', 'prefill', '--host', '127.0.0.1',
                             '--port', '8078', '--master_addr', '127.0.0.1',
                             '--local_node_rank', '0', '--engine_id', '0'],
                            env=env, capture_output=True, text=True, check=False,
                        )
                        self.assertEqual(result.returncode, 0, result.stderr)
                        invocation = json.loads(capture.read_text())
                        expected = None if version and version.startswith('0.16.') else version
                        self.assertEqual(invocation['version'], expected)
                        self.assertEqual(invocation['args'][:2], ['serve', '/models/base'])

    def test_envs_script_unsets_016_version_and_preserves_legacy(self):
        for version in (None, '0.16.0', '0.16.1rc1.dev140', '0.11.0', '0.10.2'):
            with self.subTest(version=version):
                env = dict(os.environ)
                env.pop('VLLM_VERSION', None)
                if version is not None:
                    env['VLLM_VERSION'] = version
                result = subprocess.run(
                    [
                        'bash',
                        '-c',
                        f'source "{ENVS_SCRIPT}" >/dev/null && '
                        f'"{sys.executable}" -c "import json, os; print(json.dumps(os.getenv(\'VLLM_VERSION\')))"',
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                observed = json.loads(result.stdout.strip())
                expected = None if version is None or version.startswith('0.16.') else version
                self.assertEqual(observed, expected)


if __name__ == '__main__':
    unittest.main()
