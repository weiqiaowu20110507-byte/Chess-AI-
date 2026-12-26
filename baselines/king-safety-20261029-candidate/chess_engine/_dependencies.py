"""Runtime dependencies and numeric-library thread limits."""

import sys
import time
import random
import os
import pickle
import importlib.util
import multiprocessing as mp
import threading
import tempfile
import uuid
import json
import queue
import hashlib
from contextlib import contextmanager
from datetime import datetime, timezone

# Keep numeric libraries from multiplying CPU threads in self-play workers.
os.environ['OMP_NUM_THREADS']      = '1'
os.environ['MKL_NUM_THREADS']      = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS']  = '1'

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    torch.set_num_threads(1)              # one thread per worker
    try:
        torch.set_num_interop_threads(1)  # settable only once / before parallel work
    except RuntimeError:
        pass                              # already set (old engine imported first)
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False
    torch = nn = optim = None
