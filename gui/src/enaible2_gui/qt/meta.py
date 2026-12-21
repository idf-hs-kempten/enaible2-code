"""`Property` and `Slot` for the controllers.

The PySide6 6.8 type stubs reject `notify=<Signal>` and `result="QVariant"`, which are valid
at runtime. Re-exporting both as `Any` keeps mypy useful for the rest of the code.
"""

from typing import Any

from PySide6.QtCore import Property as _Property
from PySide6.QtCore import Slot as _Slot

Property: Any = _Property
Slot: Any = _Slot
