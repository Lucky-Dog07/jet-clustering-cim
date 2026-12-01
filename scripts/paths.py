"""Directory layout of this archive. Every script resolves paths from here.

  <repo>/
    scripts/                      this file and all scripts
    data/real_data_delphes/       event samples (eejets_{Z,ZH,ttbar}.npz)
    results/offline/              offline CSV outputs
    results/hardware/             WuYue state files
    results/hardware/raw_task_results/delphes/<event>/   raw per-task JSON
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OFFLINE = os.path.join(ROOT, "results", "offline")
HW = os.path.join(ROOT, "results", "hardware")
RAW = os.path.join(HW, "raw_task_results", "delphes")
