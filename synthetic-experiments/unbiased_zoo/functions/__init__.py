"""
Functions module for Unbiased Zoo.

This module contains various black-box function implementations.
"""

from .base import BlackBoxFunction
from .quadratic import QuadraticFunction
from .logistic import LogisticLossFunction
from .quartic import QuarticFunction
from .exponential import ExponentialFunction

__all__ = ['BlackBoxFunction', 'QuadraticFunction', 'LogisticLossFunction', 'QuarticFunction', 'ExponentialFunction'] 