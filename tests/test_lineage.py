"""Which phase of an earlier config each phase of an edited one goes on from."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from phasesweep.config.models import Phase
from phasesweep.engine.lineage import _drawing, _match, _Past, _with_config


def _lr(name: str, low: float, high: float, *inherits: str, **fields: object) -> Phase:
    """Search a range of learning rates."""
    return _phase(name, inherits, lr={"type": "float", "low": low, "high": high}, **fields)


def _wd(name: str, *choices: float, inherits: Sequence[str] = (), **fields: object) -> Phase:
    """Search some weight decays."""
    return _phase(name, inherits, wd={"type": "categorical", "choices": [*choices]}, **fields)


def _warmup(name: str, *inherits: str) -> Phase:
    """Search the number of warmup steps."""
    return _phase(name, inherits, warmup={"type": "int", "low": 0, "high": 100})


def _opt(name: str, optimizer: str) -> Phase:
    """Fix an optimizer."""
    return _phase(name, (), fixed_overrides={"optimizer": optimizer})


def _phase(name: str, inherits: Sequence[str], **fields: object) -> Phase:
    """Build a phase from its searched keys and other fields."""
    space = {key: fields.pop(key) for key in ("lr", "wd", "warmup") if key in fields}
    sampler = {"type": "random", "seed": 0}
    return Phase.model_validate(
        {
            "name": name,
            "n_trials": 3 if space else 1,
            "gpu_policy": "none",
            "inherits": [*inherits],
            **({"search_space": space, "sampler": sampler} if space else {}),
            **fields,
        }
    )


_TPE = {"sampler": {"type": "tpe", "seed": 0}}
_ADAM, _MUON, _SGD = ("adam", "muon", "sgd")


def _arm(optimizer: str, high: float = 1) -> list[Phase]:
    """Search learning rates under an optimizer that a parent fixes."""
    return [_opt(optimizer, optimizer), _lr(f"lr_{optimizer}", 0, high, optimizer)]


def _own(name: str, optimizer: str, high: float = 1, **fields: object) -> Phase:
    """Search learning rates under an optimizer that the phase fixes itself."""
    return _lr(name, 0, high, fixed_overrides={"optimizer": optimizer}, **fields)


def _joint() -> Phase:
    """Search two keys at once."""
    wd = {"type": "categorical", "choices": [0, 1]}
    return _phase("joint", (), lr={"type": "float", "low": 0, "high": 1}, wd=wd)


def _part(name: str, wd: int, high: float = 1) -> Phase:
    """Search learning rates under one of the values that :func:`_joint` searches."""
    return _lr(name, 0, high, fixed_overrides={"wd": wd})


#: By edit, the phases of each config and, for the last one, the former names of each phase that is not simply the same or new.
_EDITS: dict[str, tuple[list[list[Phase]], dict[str, list[str]]]] = {
    "renamed": ([[_lr("lr", 0, 1)], [_lr("rate", 0, 1)]], {"rate": ["lr"]}),
    "renamed-and-narrowed": ([[_lr("lr", 0, 1)], [_lr("rate", 0, 0.3)]], {"rate": ["lr"]}),
    "renamed-and-fixed-elsewhere": (
        [[_lr("lr", 0, 1)], [_lr("rate", 0, 1, fixed_overrides={"wd": 0.1})]],
        {"rate": ["lr"]},
    ),
    "renamed-under-another-sampler": (
        [[_lr("lr", 0, 1), _wd("wd", 0, 1)], [_wd("wd", 0, 1), _lr("rate", 0, 1, **_TPE)]],
        {"rate": ["lr"]},
    ),
    "renamed-back": (
        [[_lr("lr", 0, 1)], [_lr("rate", 0, 1)], [_lr("lr", 0, 1)]],
        {"lr": ["rate"]},
    ),
    "former-name-used-again": (
        [[_lr("lr", 0, 1)], [_lr("rate", 0, 1)], [_lr("rate", 0, 1), _lr("lr", 0, 2)]],
        {},
    ),
    "edited-under-its-name": (
        [[_lr("lr", 0, 1)], [_lr("lr", 0, 0.5, **_TPE)]],
        {},
    ),
    "same-name-other-key": (
        [[_lr("main", 0, 1)], [_wd("main", 0, 1, fixed_overrides={"lr": 0.5})]],
        {},
    ),
    "narrowed-beside-old-search": (
        [[_lr("lr", 0, 1)], [_lr("coarse", 0, 1), _lr("lr", 0.2, 0.4)]],
        {"coarse": ["lr"]},
    ),
    "split": (
        [[_lr("lr", 0, 1)], [_lr("low", 0, 0.5), _lr("high", 0.5, 1)]],
        {"low": ["lr"], "high": ["lr"]},
    ),
    "renamed-beside-new-part": (
        [[_lr("lr", 0, 1)], [_lr("part", 0, 0.9), _lr("rate", 0, 1.5)]],
        {"rate": ["lr"]},
    ),
    "part-added-beside-edited": (
        [[_lr("lr", 0, 1)], [_lr("lr", 0, 1, fixed_overrides={"wd": 1}), _lr("part", 0, 0.5)]],
        {},
    ),
    "new-parent-takes-its-name": (
        [[_lr("first", 0, 1)], [_wd("first", 0, 1), _lr("second", 0, 1, "first")]],
        {"first": [], "second": ["first"]},
    ),
    "neighbour-dropped": (
        [[_lr("coarse", 0, 1), _lr("fine", 0, 1)], [_lr("fine", 0, 1)]],
        {},
    ),
    "neighbour-dropped-range-taken": (
        [[_lr("coarse", 0, 1), _lr("fine", 0, 0.5)], [_lr("fine", 0, 1)]],
        {"fine": ["coarse", "fine"]},
    ),
    "other-sampler-dropped": (
        [
            [_lr("random", 0, 1), _lr("tpe", 0, 1, **_TPE)],
            [_lr("tpe", 0, 1, sampler={"type": "tpe", "seed": 1})],
        ],
        {},
    ),
    "neighbour-dropped-earlier": (
        [
            [_lr("coarse", 0, 1), _lr("fine", 0, 0.5)],
            [_lr("fine", 0, 0.5)],
            [_lr("main", 0, 1)],
        ],
        {"main": ["coarse", "fine"]},
    ),
    "widened-neighbour-dropped": (
        [
            [_lr("coarse", 0, 1)],
            [_lr("coarse", 0, 2), _lr("fine", 0.2, 1)],
            [_lr("fine", 0.2, 1)],
        ],
        {},
    ),
    "renamed-after-other-was-dropped": (
        [
            [_lr("lr", 0, 1), _lr("other", 0, 0.5)],
            [_lr("lr", 0, 1)],
            [_lr("rate", 0, 1.2)],
        ],
        {"rate": ["lr"]},
    ),
    "left-for-one-run": (
        [[_lr("lr", 0, 1), _wd("wd", 0, 1)], [_wd("wd", 0, 1)], [_lr("lr", 0, 2), _wd("wd", 0, 1)]],
        {"lr": ["lr"]},
    ),
    "left-for-one-run-back-renamed": (
        [
            [_lr("lr", 0, 1), _wd("wd", 0, 1)],
            [_wd("wd", 0, 1)],
            [_lr("rate", 0, 1), _wd("wd", 0, 1)],
        ],
        {"rate": ["lr"]},
    ),
    "both-renamed": (
        [[_lr("a", 0, 1), _lr("b", 0, 1)], [_lr("rate", 0, 1), _lr("other", 0, 1)]],
        {"rate": ["a"], "other": ["b"]},
    ),
    "both-renamed-widened-reordered": (
        [[_lr("b", 0, 0.5), _lr("a", 0, 1)], [_lr("a2", 0, 1.2), _lr("b2", 0, 0.6)]],
        {"a2": ["a"], "b2": ["b"]},
    ),
    "both-renamed-one-widened-past-other": (
        [[_lr("x", 0, 0.5), _lr("b", 0, 0.9)], [_lr("b2", 0, 0.9), _lr("x2", 0, 1.25)]],
        {"b2": ["b"], "x2": ["x"]},
    ),
    "one-dropped-other-renamed-narrowed": (
        [[_lr("a", 0, 1), _lr("b", 0, 0.5)], [_lr("rate", 0, 0.4)]],
        {"rate": ["a", "b"]},
    ),
    "twin-dropped-other-renamed": (
        [[_lr("a", 0, 1), _lr("b", 0, 1)], [_lr("rate", 0, 1)]],
        {"rate": ["a", "b"]},
    ),
    "twin-dropped-other-renamed-back": (
        [
            [_lr("lr", 0, 1)],
            [_lr("equal", 0, 1), _lr("rate", 0, 1)],
            [_lr("lr", 0, 1)],
        ],
        {"lr": ["equal"]},
    ),
    "names-traded": (
        [[_lr("a", 0, 1), _lr("b", 0, 0.5)], [_lr("b", 0, 1), _lr("a", 0, 0.5)]],
        {"a": ["b"], "b": ["a"]},
    ),
    "name-reused-for-other-optimizer": (
        [
            [_opt("adam", _ADAM), _lr("lr", 0, 1, "adam")],
            [
                _opt("adam", _ADAM),
                _opt("muon", _MUON),
                _lr("lr_adam", 0, 1, "adam"),
                _lr("lr", 0, 1, "muon"),
            ],
        ],
        {"lr_adam": ["lr"], "lr": []},
    ),
    "both-arm-names-reused": (
        [
            [_opt("opt", _ADAM), _lr("lr", 0, 1, "opt")],
            [
                _opt("opt", _MUON),
                _opt("opt_adam", _ADAM),
                _lr("lr", 0, 1, "opt"),
                _lr("lr_adam", 0, 1, "opt_adam"),
            ],
        ],
        {"opt_adam": ["opt"], "opt": [], "lr_adam": ["lr"], "lr": []},
    ),
    "arms-one-put-first": (
        [
            [_opt("opt1", _ADAM), _lr("lr1", 0, 1, "opt1")],
            [
                _opt("opt1", _MUON),
                _lr("lr1", 0, 1, "opt1"),
                _opt("opt2", _ADAM),
                _lr("lr2", 0, 1, "opt2"),
            ],
        ],
        {"opt1": [], "opt2": ["opt1"], "lr1": [], "lr2": ["lr1"]},
    ),
    "arms-first-dropped": (
        [
            [
                _opt("opt1", _ADAM),
                _lr("lr1", 0, 1, "opt1"),
                _opt("opt2", _MUON),
                _lr("lr2", 0, 1, "opt2"),
                _opt("opt3", _SGD),
                _lr("lr3", 0, 1, "opt3"),
            ],
            [
                _opt("opt1", _MUON),
                _lr("lr1", 0, 1, "opt1"),
                _opt("opt2", _SGD),
                _lr("lr2", 0, 1, "opt2"),
            ],
        ],
        {"opt1": ["opt2"], "lr1": ["lr2"], "opt2": ["opt3"], "lr2": ["lr3"]},
    ),
    "renamed-as-parent-is-split": (
        [
            [
                _phase("opt", (), wd={"type": "categorical", "choices": [0, 1]}),
                _lr("lr", 0, 1, "opt"),
            ],
            [
                _phase("off", (), fixed_overrides={"wd": 0}),
                _phase("on", (), fixed_overrides={"wd": 1}),
                _lr("lr_off", 0, 1, "off"),
                _lr("added", 0, 1, "on"),
            ],
        ],
        {"lr_off": ["lr"], "added": ["lr"]},
    ),
    "arms-first-dropped-second-widened": (
        [
            [
                _opt("opt1", _ADAM),
                _lr("lr1", 0, 1, "opt1"),
                _opt("opt2", _MUON),
                _lr("lr2", 0, 1, "opt2"),
            ],
            [_opt("opt1", _MUON), _lr("lr1", 0, 1.2, "opt1")],
        ],
        {"opt1": ["opt2"], "lr1": ["lr2"]},
    ),
    "arms-one-put-first-one-narrowed": (
        [
            [_opt("opt1", _ADAM), _lr("lr1", 0, 1, "opt1")],
            [
                _opt("opt1", _MUON),
                _lr("lr1", 0, 1, "opt1"),
                _opt("opt2", _ADAM),
                _lr("lr2", 0, 0.9, "opt2"),
            ],
        ],
        {"opt1": [], "opt2": ["opt1"], "lr1": [], "lr2": ["lr1"]},
    ),
    "row-first-dropped": (
        [
            [
                _wd("phase1", 0, 1),
                _lr("phase2", 0, 1, "phase1"),
                _warmup("phase3", "phase2"),
            ],
            [_lr("phase1", 0, 1), _warmup("phase2", "phase1")],
        ],
        {"phase1": ["phase2"], "phase2": ["phase3"]},
    ),
    "row-one-put-first": (
        [
            [_lr("phase1", 0, 1), _wd("phase2", 0, 1, inherits=["phase1"])],
            [
                _warmup("phase1"),
                _lr("phase2", 0, 1.2, "phase1"),
                _wd("phase3", 0, 1, inherits=["phase2"]),
            ],
        ],
        {"phase1": [], "phase2": ["phase1"], "phase3": ["phase2"]},
    ),
    "same-key-row-first-dropped": (
        [
            [_lr("phase1", 0, 1), _lr("phase2", 0, 0.5), _wd("phase3", 0, 1)],
            [_lr("phase1", 0, 0.5), _wd("phase2", 0, 1)],
        ],
        {"phase1": ["phase2"], "phase2": ["phase3"]},
    ),
    "same-key-pair-first-dropped": (
        [[_lr("phase1", 0, 1), _lr("phase2", 0, 0.5)], [_lr("phase1", 0, 0.5)]],
        {"phase1": ["phase1", "phase2"]},
    ),
    "same-key-row-first-dropped-second-widened": (
        [
            [_lr("phase1", 0, 1), _lr("phase2", 0, 0.5), _wd("phase3", 0, 1)],
            [_lr("phase1", 0, 0.6), _wd("phase2", 0, 1)],
        ],
        {"phase1": ["phase1", "phase2"], "phase2": ["phase3"]},
    ),
    "sampler-row-coarse-dropped": (
        [
            [_lr("phase1", 0, 1), _lr("phase2", 0, 0.5), _lr("phase3", 0, 0.5, **_TPE)],
            [_lr("phase1", 0, 0.5), _lr("phase2", 0, 0.5, **_TPE)],
        ],
        {"phase1": ["phase2"], "phase2": ["phase3"]},
    ),
    "samplers-trade-names": (
        [
            [_lr("a", 0, 1), _lr("b", 0, 1, **_TPE)],
            [_lr("a", 0, 1, **_TPE), _lr("b", 0, 1)],
        ],
        {"a": ["b"], "b": ["a"]},
    ),
    "row-dropped-one-put-back": (
        [
            [_lr("phase1", 0, 1), _wd("phase2", 0, 1)],
            [_wd("phase1", 0, 1)],
            [_lr("phase1", 0, 1), _wd("phase2", 0, 1)],
        ],
        {"phase2": ["phase1"]},
    ),
    "fixed-arms-first-dropped-second-widened": (
        [
            [
                _lr("lr1", 0, 1, fixed_overrides={"optimizer": _ADAM}),
                _lr("lr2", 0, 1, fixed_overrides={"optimizer": _MUON}),
            ],
            [_lr("lr1", 0, 1.2, fixed_overrides={"optimizer": _MUON})],
        ],
        {"lr1": ["lr2"]},
    ),
    "arm-put-back-in-place-of-other": (
        [
            [
                _lr("lr1", 0, 1, fixed_overrides={"optimizer": _ADAM}),
                _lr("lr2", 0, 1, fixed_overrides={"optimizer": _MUON}),
            ],
            [_lr("lr1", 0, 1, fixed_overrides={"optimizer": _MUON})],
            [_lr("lr1", 0, 1, fixed_overrides={"optimizer": _ADAM})],
        ],
        {},
    ),
    "arms-with-overlapping-parents-first-dropped": (
        [
            [
                _wd("wd1", 4, 5),
                _lr("lr1", 0, 1, "wd1"),
                _wd("wd2", 1, 2, 4),
                _lr("lr2", 0, 1, "wd2"),
            ],
            [_wd("wd1", 1, 2, 4), _lr("lr1", 0, 1, "wd1")],
        ],
        {"wd1": ["wd1", "wd2"], "lr1": ["lr1", "lr2"]},
    ),
    "sampler-pair-first-dropped": (
        [[_lr("phase1", 0, 1), _lr("phase2", 0, 1, **_TPE)], [_lr("phase1", 0, 1, **_TPE)]],
        {"phase1": ["phase1", "phase2"]},
    ),
    "widened-beside-twin-and-new-search": (
        [
            [_lr("random", 0, 1), _lr("tpe", 0, 1, **_TPE)],
            [_lr("random", 0, 1.2), _lr("tpe", 0, 1, **_TPE), _lr("probe", 0, 2)],
        ],
        {},
    ),
    "arms-one-at-a-time": (
        [[*_arm(_ADAM), *_arm(_MUON)], _arm(_MUON), _arm(_ADAM, 0.8)],
        {"adam": ["adam"], "lr_adam": ["lr_adam"]},
    ),
    "fixed-arms-one-at-a-time": (
        [[_own("a", _ADAM), _own("m", _MUON)], [_own("m", _MUON)], [_own("a", _ADAM, 0.8)]],
        {"a": ["a"]},
    ),
    "samplers-one-at-a-time": (
        [
            [_lr("random", 0, 1), _lr("tpe", 0, 1, **_TPE)],
            [_lr("tpe", 0, 1, **_TPE)],
            [_lr("random", 0, 1)],
        ],
        {"random": ["random"]},
    ),
    "coarse-back-in-place-of-fine": (
        [
            [_lr("coarse", 0, 1), _lr("fine", 0, 0.5)],
            [_lr("fine", 0, 0.5)],
            [_lr("coarse", 0, 0.8)],
        ],
        {"coarse": ["coarse", "fine"]},
    ),
    "replaced-then-back-narrower": (
        [[_lr("lr", 0, 1)], [_lr("lr2", 0, 0.3)], [_lr("lr", 0, 0.8), _lr("lr2", 0, 0.3)]],
        {"lr": ["lr"]},
    ),
    "former-search-back-beside-narrowed": (
        [[_lr("lr", 0, 1)], [_lr("lr", 0, 0.5)], [_lr("lr", 0, 0.5), _lr("coarse", 0, 1)]],
        {"coarse": ["lr"]},
    ),
    "former-range-refined": (
        [
            [_lr("lr", 0.2, 0.6)],
            [_lr("lr", 0, 1)],
            [_lr("lr", 0, 1), _lr("fine", 0.2, 0.6, **_TPE)],
        ],
        {},
    ),
    "sampler-added-after-other-edit": (
        [
            [_lr("lr", 0, 1), _wd("wd", 0, 1)],
            [_lr("lr", 0, 1), _wd("wd", 0, 1, 2)],
            [_lr("lr", 0, 1), _wd("wd", 0, 1, 2), _lr("lr_tpe", 0, 1, **_TPE)],
        ],
        {},
    ),
    "narrowed-beside-new-wide": (
        [[_lr("lr", 0, 1)], [_lr("lr", 0, 0.5), _lr("wide", 0, 10)]],
        {"wide": ["lr"]},
    ),
    "both-halved": (
        [
            [_lr("coarse", 0, 1), _lr("fine", 0, 0.5)],
            [_lr("coarse", 0, 0.5), _lr("fine", 0, 0.25)],
        ],
        {"coarse": ["coarse", "fine"], "fine": ["coarse", "fine"]},
    ),
    "neighbour-replaced": ([[_joint(), _lr("lr", 0, 1)], [_joint(), _wd("wd", 0, 1)]], {}),
    "name-reused-old-under-tpe": (
        [[_own("lr", _ADAM)], [_own("lr", _MUON), _own("lr_adam", _ADAM, **_TPE)]],
        {"lr": [], "lr_adam": ["lr"]},
    ),
    "fixed-arm-put-first-old-narrowed": (
        [
            [_own("lr1", _ADAM), _own("lr2", _MUON)],
            [_own("lr1", _SGD), _own("lr2", _ADAM, 0.5), _own("lr3", _MUON)],
        ],
        {"lr1": [], "lr2": ["lr1"], "lr3": ["lr2"]},
    ),
    "parent-settled-row-moved-up": (
        [
            [_lr("phase1", 0, 1), _wd("phase2", 0, 1, inherits=["phase1"])],
            [_wd("phase1", 0, 1, fixed_overrides={"lr": 0.5})],
        ],
        {"phase1": ["phase2"]},
    ),
    "joint-split-by-value": (
        [[_joint()], [_part("off", 0), _part("on", 1)]],
        {"off": ["joint"], "on": ["joint"]},
    ),
    "joint-split-over-two-days": (
        [[_joint()], [_part("off", 0)], [_part("off", 0), _part("on", 1)]],
        {"on": ["joint"]},
    ),
    "joint-back-after-its-parts": (
        [[_joint()], [_part("off", 0)], [_part("on", 1)], [_joint()]],
        {"joint": ["off", "on"]},
    ),
    "parts-merged": (
        [[_part("off", 0), _part("on", 1)], [_joint()]],
        {"joint": ["off", "on"]},
    ),
    "chain-merged": (
        [[_lr("lr", 0, 1), _wd("wd", 0, 1, inherits=["lr"])], [_joint()]],
        {"joint": ["lr", "wd"]},
    ),
    "halves-merged": (
        [[_lr("low", 0, 1), _lr("high", 1, 2)], [_lr("low", 0, 2)]],
        {"low": ["high", "low"]},
    ),
    "both-renamed-one-split": (
        [
            [_lr("coarse", 0, 2), _lr("fine", 0, 0.5)],
            [_lr("low", 0, 0.25), _lr("high", 0.25, 0.5)],
        ],
        {"low": ["coarse", "fine"], "high": ["coarse", "fine"]},
    ),
    "former-range-back-beside-wider": (
        [[_lr("lr", 0, 0.5)], [_lr("lr", 0, 1)], [_lr("lr", 0, 1), _lr("fine", 0, 0.5)]],
        {"fine": ["lr"]},
    ),
    "name-back-wider-beside-other-sampler": (
        [
            [_lr("lr", 0, 1)],
            [_lr("lr_tpe", 0, 1, **_TPE)],
            [_lr("lr", 0, 2), _lr("lr_tpe", 0, 1, **_TPE)],
        ],
        {"lr": ["lr"]},
    ),
    "back-at-another-number-narrowed": (
        [
            [_lr("phase1", 0, 1), _wd("phase2", 0, 1)],
            [_wd("phase1", 0, 1)],
            [_wd("phase1", 0, 1), _lr("phase2", 0, 0.8)],
        ],
        {"phase2": ["phase1"]},
    ),
    "moved-up-then-widened": (
        [
            [_lr("phase1", 0.2, 0.6, **_TPE), _lr("phase2", 0, 1)],
            [_lr("phase1", 0, 1)],
            [_lr("phase1", 0, 1.2)],
        ],
        {},
    ),
    "neighbour-of-settled-search": (
        [
            [_lr("tune", 0, 1), _joint()],
            [_wd("tune", 0, 1, fixed_overrides={"lr": 0.3}), _joint()],
        ],
        {},
    ),
    "neighbour-of-narrowed-search": (
        [[_lr("wide", 0, 1), _lr("lr", 0, 0.5)], [_lr("wide", 0, 0.4), _lr("lr", 0, 0.5)]],
        {},
    ),
    "joint-to-phase-per-key": (
        [[_joint()], [_wd("wd", 0, 1), _lr("lr", 0, 1, "wd")]],
        {"wd": ["joint"], "lr": ["joint"]},
    ),
    "child-of-split": (
        [
            [_joint(), _warmup("warmup", "joint")],
            [_part("off", 0), _part("on", 1), _warmup("w_off", "off"), _warmup("w_on", "on")],
        ],
        {"off": ["joint"], "on": ["joint"], "w_off": ["warmup"], "w_on": ["warmup"]},
    ),
    "arm-renamed-with-parent": (
        [
            [_opt("opt", _ADAM), _lr("lr", 0, 1, "opt")],
            [_opt("adam", _ADAM), _lr("lr_adam", 0, 1, "adam")],
        ],
        {"adam": ["opt"], "lr_adam": ["lr"]},
    ),
}


def _ran(configs: Sequence[Mapping[str, _Past]]) -> set[tuple[int, str]]:
    """Let every phase of the configs have trials."""
    return {past.place for config in configs for past in config.values()}


@pytest.mark.parametrize("edit", _EDITS)
def test_edit_matches_phases(edit: str) -> None:
    """A phase goes on from the one it was before the edit, whatever that changed beside its name."""
    history, renamed = _EDITS[edit]
    configs: list[Mapping[str, _Past]] = []
    for phases in history:
        drawing = {phase.name: _drawing(phase) for phase in phases}
        configs = _with_config(configs, drawing, _match(configs, drawing, _ran(configs)))

    before, after = configs[-2:]
    assert {name: sorted(old for _, old in past.was) for name, past in after.items()} == {
        name: renamed.get(name, [name] if name in before else []) for name in after
    }


def test_renamed_twice_before_it_ran() -> None:
    """Each config that ran is a step of its own, also for a phase that the run did not come to."""
    history = [
        [_wd("wd", 0, 1), _lr("lr", 0, 1)],
        [_wd("wd", 0, 1, 2), _lr("rate", 0, 1.2)],
        [_wd("wd", 0, 1, 2), _lr("speed", 0, 1.2)],
    ]
    configs: list[Mapping[str, _Past]] = []
    for phases in history:
        drawing = {phase.name: _drawing(phase) for phase in phases}
        ran = _ran(configs) - {(1, "rate")}
        configs = _with_config(configs, drawing, _match(configs, drawing, ran))

    assert configs[-1]["speed"].line == {(2, "speed"), (1, "rate"), (0, "lr")}


def test_dropped_phase_put_back() -> None:
    """``phase1`` was dropped, so ``phase2`` had its number for one run."""
    first, second = _drawing(_lr("phase1", 0, 1)), _drawing(_wd("phase2", 0, 1))
    configs: list[Mapping[str, _Past]] = []
    for drawing in ({"phase1": first, "phase2": second}, {"phase1": second}):
        configs = _with_config(configs, drawing, _match(configs, drawing, _ran(configs)))

    back = _match(configs, {"phase1": first, "phase2": second}, _ran(configs))

    assert back == {"phase1": [(0, "phase1")], "phase2": [(1, "phase1")]}


def test_unrun_phase_gives_way_to_one_with_trials() -> None:
    """The run was stopped before ``fine``. The search that is left after the edit goes on from ``coarse``, which has trials, although it is closer to ``fine``."""
    before = {phase.name: _drawing(phase) for phase in (_lr("coarse", 0, 1), _lr("fine", 0, 0.5))}
    configs = _with_config([], before, _match([], before, ()))

    edited = {"main": _drawing(_lr("main", 0, 0.6))}

    assert (0, "coarse") in _match(configs, edited, {(0, "coarse")})["main"]
