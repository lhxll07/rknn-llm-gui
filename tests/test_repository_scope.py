"""Keep the official GUI independent from the split research repository."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RepositoryScopeTests(unittest.TestCase):
    def test_research_entrypoints_are_removed(self):
        for relative in ('native_converter', 'native_npu',
                         'tools/build_open_npu.py', 'tools/build_iwagumi_backend.py',
                         'tools/build_rk3588_backend.py', 'tools/run_gguf_abba.py'):
            with self.subTest(path=relative):
                self.assertFalse((ROOT / relative).exists())

    def test_official_conversion_and_gui_are_retained(self):
        for relative in ('gui/worker.py', 'gui/runtime.py', 'gui/server.py',
                         'installer/install.sh', 'installer/install.ps1',
                         'rkllm-toolkit/packages/requirements.txt',
                         'tools/download_modelscope_snapshot.py'):
            with self.subTest(path=relative):
                self.assertTrue((ROOT / relative).is_file())

    def test_gui_does_not_import_research_packages(self):
        for source in (ROOT / 'gui').glob('*.py'):
            text = source.read_text()
            for dependency in ('native_converter', 'native_npu', 'rk3588-llm', 'iwagumi'):
                with self.subTest(path=source.name, dependency=dependency):
                    self.assertNotIn(dependency, text)


if __name__ == '__main__':
    unittest.main()
