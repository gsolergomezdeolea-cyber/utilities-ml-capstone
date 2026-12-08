"""AI for Finance capstone: ML and sector expertise in European utility stock selection.

Compatibility note: results were produced with pandas 3, whose DataFrame.stack keeps
missing values. On pandas 2.x (the Google Colab default) the same behaviour is obtained
with future_stack=True, which is set here so both versions build identical panels.
"""
import pandas as _pd

if int(_pd.__version__.split(".")[0]) < 3:
    _original_stack = _pd.DataFrame.stack

    def _stack(self, *args, **kwargs):
        kwargs.setdefault("future_stack", True)
        if kwargs["future_stack"]:
            kwargs.pop("dropna", None)
        return _original_stack(self, *args, **kwargs)

    _pd.DataFrame.stack = _stack
