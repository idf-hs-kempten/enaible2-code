"""Switch shaker and traffic light off (systemd ExecStopPost, or by hand).

python -m enaible2_gui.tools.outputs_off
"""

from __future__ import annotations

import sys


def main() -> int:
    from ..config import load_app_config
    from ..hardware.gpio import create_gpio

    config, warnings = load_app_config()
    for text in warnings:
        print(f"WARNING: {text}")
    gpio = create_gpio(config.gpio)
    gpio.cleanup()
    print(f"Outputs off ({gpio.kind}){': ' + gpio.fault if gpio.fault else ''}")
    return 0 if not gpio.fault else 1


if __name__ == "__main__":
    sys.exit(main())
