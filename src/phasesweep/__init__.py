"""phasesweep: YAML-driven phase-chained hyperparameter sweeps.

Every public name but ``__version__`` is imported on first use. A trainer runs
``from phasesweep import report_objective`` once per trial, and loading the engine with
Optuna and Pydantic there would cost it 0.2 s and 39 MB for nothing it calls.
"""

from phasesweep._metadata import __version__

# isort: split
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from phasesweep.config.io import load_experiment
    from phasesweep.config.models import Experiment
    from phasesweep.engine.read import experiment_status
    from phasesweep.engine.run import run_experiment
    from phasesweep.engine.selection import NoFeasibleTrialError
    from phasesweep.engine.state import Winner
    from phasesweep.errors import ProcessCleanupUncertainError, UnsafeProcessCleanupError
    from phasesweep.reporting import report_objective

__all__ = [
    "Experiment",
    "NoFeasibleTrialError",
    "ProcessCleanupUncertainError",
    "UnsafeProcessCleanupError",
    "Winner",
    "__version__",
    "experiment_status",
    "load_experiment",
    "report_objective",
    "run_experiment",
]

#: The module that defines each public name loaded on first use.
_DEFINED_IN = {
    "Experiment": "phasesweep.config.models",
    "NoFeasibleTrialError": "phasesweep.engine.selection",
    "ProcessCleanupUncertainError": "phasesweep.errors",
    "UnsafeProcessCleanupError": "phasesweep.errors",
    "Winner": "phasesweep.engine.state",
    "experiment_status": "phasesweep.engine.read",
    "load_experiment": "phasesweep.config.io",
    "report_objective": "phasesweep.reporting",
    "run_experiment": "phasesweep.engine.run",
}


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


if not TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        """Import a public name from its defining module and bind it here.

        Static checkers see the names through the ``TYPE_CHECKING`` imports instead, so a
        misspelt name stays an error for them.

        :param str name: Attribute looked up on the package and not yet bound.
        :raises AttributeError: If ``name`` is not a public name.
        :return object: The public object.
        """
        module = _DEFINED_IN.get(name)
        if module is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(import_module(module), name)
        globals()[name] = value
        return value
