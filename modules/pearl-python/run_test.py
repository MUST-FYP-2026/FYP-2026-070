"""Run the bundled three-pair Python PEARL test into ./results."""
from pathlib import Path
import sys

from review_pearl_fb_mip4 import main

if __name__ == '__main__':
    if '--out' not in sys.argv:
        sys.argv.extend(['--out', str(Path(__file__).resolve().parent / 'results')])
    main()
