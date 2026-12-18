#!/usr/bin/env python3
"""Absolute-path entry point; requires no package install or activation."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "repair-training":
        from dreamnav_finish.recovery import main as recovery_main
        return recovery_main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "quantization":
        from dreamnav_finish.quantization import main as quantization_main
        return quantization_main(sys.argv[2:])
    from dreamnav_finish.parallel import main as workflow_main
    return workflow_main()


if __name__ == "__main__":
    sys.exit(main())
