import sys
from pathlib import Path

# The training scripts import their siblings, as they do when run directly.
sys.path.insert(0, str(Path(__file__).parents[1]))
