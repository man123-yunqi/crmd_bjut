"""Compose a task A candidate with the incumbent's Toluene decisions."""

import hashlib
import json
from pathlib import Path

from controlled_resume import Model, checkpoint_digest, np

RULE = "task-a/toluene-incumbent/v1"


class TolueneGuard:
    def __init__(self, core, incumbent):
        if core.meta["classes"] != incumbent.meta["classes"] or core.meta["paths"] != incumbent.meta["paths"]:
            raise ValueError("The core and incumbent must use the same input and output schema")
        self.core = core
        self.incumbent = incumbent
        self.meta = core.meta
        self.toluene = self.meta["classes"].index("Toluene")

    def predict(self, x):
        next_probs = self.core.predict(x)
        prior_probs = self.incumbent.predict(x)
        next_toluene = next_probs.argmax(axis=1) == self.toluene
        prior_toluene = prior_probs.argmax(axis=1) == self.toluene
        return np.where((next_toluene != prior_toluene)[:, None], prior_probs, next_probs)


def save_guard(path, core_path, incumbent_path):
    artifact = {"rule": RULE, "core": core_path.name, "incumbent": str(incumbent_path.resolve()),
                "core_sha256": checkpoint_digest(core_path),
                "incumbent_sha256": checkpoint_digest(incumbent_path)}
    path.write_text(json.dumps(artifact, sort_keys=True, indent=2), encoding="utf-8")


def load_guard(path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec["rule"] != RULE:
        raise ValueError("Unknown prediction routing rule")
    core, incumbent = path.parent / spec["core"], Path(spec["incumbent"])
    identities = tuple(checkpoint_digest(file) for file in (core, incumbent))
    if identities != (spec["core_sha256"], spec["incumbent_sha256"]):
        raise ValueError("Guard checkpoint digest mismatch")
    identity = "sha256:" + hashlib.sha256("|".join((RULE, *identities)).encode()).hexdigest()
    return TolueneGuard(Model.load(core), Model.load(incumbent)), identity
