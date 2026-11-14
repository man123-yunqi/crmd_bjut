"""Self-evolving training harness for the AI+ industrial model challenge.

The harness is deliberately dependency-light: NumPy plus the Python standard
library.  The LLM driver (PyTRiO) is optional and can be disabled entirely;
the rule engine must always be able to finish a closed loop offline.
"""

__version__ = "0.1.0"
