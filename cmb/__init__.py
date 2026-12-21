"""Condition-Module Bank (CMB): continual fault diagnosis with the MZ detector.

Public interface:
    CMB                     one bank + router + detector + naming (few-shot, operator or autonomous mode)
    run_protocol, summarise the archived MZ evaluation on a feature cache
    synthetic_features      a small synthetic feature cache for demos and tests
"""
from .api import CMB, MODES, run_protocol, summarise, synthetic_features, paper

__all__ = ['CMB', 'MODES', 'run_protocol', 'summarise', 'synthetic_features', 'paper']
__version__ = '1.0.0'
