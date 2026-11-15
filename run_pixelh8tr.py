"""Launcher script (used by PyInstaller and for running without -m)."""
import sys

from pixelh8tr.__main__ import main

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
