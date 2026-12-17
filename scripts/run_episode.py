"""Source-tree entry point, equivalent to the installed embodive-run command."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embodive.runner import main

if __name__ == "__main__":
    main()
