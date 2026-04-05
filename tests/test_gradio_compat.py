import ast
import unittest
from pathlib import Path


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class GradioCompatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = APP_PATH.read_text(encoding="utf-8")
        module = ast.parse(source, filename=str(APP_PATH))

        target = None
        for node in module.body:
            if isinstance(node, ast.FunctionDef) and node.name == "_split_gradio_blocks_and_launch_kwargs":
                target = node
                break

        if target is None:
            raise AssertionError("compat helper not found in app.py")

        isolated_module = ast.Module(body=[target], type_ignores=[])
        ast.fix_missing_locations(isolated_module)
        namespace = {}
        exec(compile(isolated_module, str(APP_PATH), "exec"), namespace)
        cls.split_kwargs = staticmethod(namespace["_split_gradio_blocks_and_launch_kwargs"])

    def test_gradio5_style_kwargs_stay_on_blocks(self):
        class Blocks:
            def __init__(self, css=None, theme=None, title=None):
                pass

            def launch(self, share=None):
                pass

        FakeGradio = type("FakeGradio", (), {"Blocks": Blocks})

        self.split_kwargs.__globals__["inspect"] = __import__("inspect")
        self.split_kwargs.__globals__["gr"] = FakeGradio

        blocks_kwargs, launch_kwargs = self.split_kwargs(css="x", theme="dark", share=True)

        self.assertEqual(blocks_kwargs, {"css": "x", "theme": "dark"})
        self.assertEqual(launch_kwargs, {"share": True})

    def test_gradio6_style_kwargs_move_to_launch(self):
        class Blocks:
            def __init__(self, title=None):
                pass

            def launch(self, share=None, css=None, theme=None):
                pass

        FakeGradio = type("FakeGradio", (), {"Blocks": Blocks})

        self.split_kwargs.__globals__["inspect"] = __import__("inspect")
        self.split_kwargs.__globals__["gr"] = FakeGradio

        blocks_kwargs, launch_kwargs = self.split_kwargs(css="x", theme="dark", share=True)

        self.assertEqual(blocks_kwargs, {})
        self.assertEqual(launch_kwargs, {"css": "x", "theme": "dark", "share": True})


if __name__ == "__main__":
    unittest.main()
