"""Compatibility import for the shared preprocessing implementation."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_preprocessing.model_data import *
