"""Make `inpaint` (the model package) and the Flask app modules importable."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                       # inpaint/  -> `import inpaint`
sys.path.insert(0, os.path.join(ROOT, 'app'))  # inpaint/app -> `import app`
