import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import venv


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'verify_release_runtime.py'
MODULES = {
    'client': ('dotenv', 'requests', 'openai', 'pydantic', 'pydantic_core', 'jiter'),
    'worker': ('numpy', 'PIL', 'pdfplumber', 'pypdf', 'pypdfium2', 'nano_vectordb',
               'psutil', 'torch', 'torchvision', 'transformers', 'safetensors'),
}


class ReleaseRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        builder = venv.EnvBuilder(with_pip=False)
        cls.python = builder.ensure_directories(tmp.name).env_exec_cmd
        builder.create(tmp.name)
        cls.site_packages = Path(subprocess.check_output(
            [cls.python, '-I', '-B', '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'],
            text=True,
        ).strip())
        cls.site_packages.mkdir(parents=True, exist_ok=True)
        for names in MODULES.values():
            for name in names:
                (cls.site_packages / (name + '.py')).write_text('__version__ = "fixture"\n', encoding='utf-8')

    def preflight(self, role, isolated):
        command = [self.python, '-B']
        if isolated:
            command.append('-I')
        process = subprocess.run(
            [*command, str(SCRIPT), '--role', role], capture_output=True, text=True, timeout=30,
        )
        return process, json.loads(process.stdout)

    def test_rejects_non_isolated_interpreters_before_checking_imports(self):
        for role in MODULES:
            with self.subTest(role=role):
                process, result = self.preflight(role, isolated=False)
                self.assertEqual(process.returncode, 1, result)
                self.assertFalse(result['passed'])
                self.assertFalse(result['isolated'])
                self.assertEqual(result['modules'], {})
                self.assertIn('-I', result['error'])

    def test_isolated_imports_can_pass_without_loading_models(self):
        for role, names in MODULES.items():
            with self.subTest(role=role):
                process, result = self.preflight(role, isolated=True)
                self.assertEqual(process.returncode, 0, result)
                self.assertTrue(result['passed'])
                self.assertTrue(result['isolated'])
                self.assertFalse(result['models_loaded'])
                self.assertEqual(set(result['modules']), set(names))
                self.assertTrue(all(m['ok'] and m['version'] == 'fixture'
                                    for m in result['modules'].values()))
