"""
Unbiased Zoo - A package for gradient estimation methods.

This package provides various gradient estimators for black-box functions.
"""

from .factory import create_estimator

__version__ = "0.1.0"
__all__ = ['create_estimator'] 