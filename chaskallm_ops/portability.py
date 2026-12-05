# SPDX-License-Identifier: Apache-2.0
"""FA4/TK portability shim for ChaskaLLM (additive, stdlib only).

Makes the kernel corpus-admission verdicts portable and replayable:

* builds 10 fixed probe scenarios (fixture manifests + splits with constant
  bytes) and records the KERNEL-computed admission reports from
  chaskallm_ops.corpus_admission.admit_corpus; this module never computes an
  admission verdict itself,
* normalizes the one machine-dependent field (the absolute manifest path)
  to its basename and hashes parity over strict canonical JSON bytes of the
  normalized reports (sorted keys, compact separators, NaN/Inf rejected,
  duplicate keys rejected on decode),
* fail-closed verification: rebuilds every fixture from the same constant
  bytes in a fresh run-local directory, recomputes admit_corpus, and requires
  exact equality with the recorded reports; any drift raises,
* honest labels only: production_admission is NOT_EVALUATED; the kernel has
  no lambda field so lambda_status is recorded NOT_PRESENT_IN_KERNEL; every
  recorded report must carry training_executed=False, execution_authority=
  False, publication_eligible=False (no-execution posture), and no
  manufactured green.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .corpus_admission import REPORT_SCHEMA, admit_corpus

PORTABILITY_SCHEMA = "szl.chaskallm.portability/v1"
PRODUCTION_ADMISSION = "NOT_EVALUATED"
LAMBDA_STATUS = "NOT_PRESENT_IN_KERNEL"
UNSIGNED_POSTURE = (
    "UNSIGNED-honest: the kernel emits no signatures; reports carry "
    "training_executed=false, execution_authority=false, publication_eligible=false."
)

FIXED_BASE_MODEL = "szl/chaska-portability-fixture"
FIXED_BASE_REVISION = "a" * 40
FIXED_TRAIN_SPLIT = "train"
FIXED_HELDOUT_SPLITS = ("test",)


def _reject_constant(name: str) -> Any:
    raise ValueError("non-JSON constant rejected: " + name)


def _reject_dupes(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate key in JSON object: %r" % k)
        out[k] = v
    return out


def strict_loads(data: Any) -> Any:
    """Decode JSON bytes/str strictly: no NaN/Inf constants, no duplicate keys."""
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode("utf-8")
    return json.loads(
        data, object_pairs_hook=_reject_dupes, parse_constant=_reject_constant
    )


def canon(obj: Any) -> bytes:
    """Strict canonical JSON bytes (sorted keys, compact, allow_nan=False)."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def self_hash() -> str:
    """SHA-256 hex of this module's own file bytes."""
    with open(__file__, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def self_relpath() -> str:
    """Run-relative POSIX-style relpath of this module (portability anchor)."""
    return os.path.relpath(__file__, os.getcwd()).replace(os.sep, "/")


def _row(prompt: str, answer: Optional[str] = "ok") -> Dict[str, Any]:
    messages = [{"role": "user", "content": prompt}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return {"messages": messages}


def _split_bytes(rows: List[Dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n" for row in rows
    ).encode("utf-8")


def _write_split(root: Path, name: str, raw: bytes, declared_sha: Optional[str] = None,
                 declared_rows: Optional[int] = None, declared_path: Optional[str] = None) -> Dict[str, Any]:
    path = root / (name + ".jsonl")
    path.write_bytes(raw)
    return {
        "path": declared_path if declared_path is not None else path.name,
        "rows": declared_rows if declared_rows is not None else len(
            [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
        ),
        "sha256": declared_sha if declared_sha is not None else hashlib.sha256(raw).hexdigest(),
    }


def _write_manifest(root: Path, splits: Dict[str, Any], training_eligible: bool = True) -> Tuple[Path, str]:
    manifest = {
        "schema": "szl.forge-curriculum/v1",
        "training_eligible": training_eligible,
        "splits": splits,
    }
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    path = root / "manifest.json"
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _scenario_valid_disjoint(root: Path) -> Tuple[Path, str]:
    train = _split_bytes([_row("alpha prompt"), _row("beta prompt")])
    test = _split_bytes([_row("gamma prompt", None)])
    splits = {
        "train": _write_split(root, "train", train),
        "test": _write_split(root, "test", test),
    }
    return _write_manifest(root, splits)


def _scenario_valid_with_assistant(root: Path) -> Tuple[Path, str]:
    train = _split_bytes([_row("delta prompt", "delta answer")])
    test = _split_bytes([_row("epsilon prompt", None)])
    splits = {
        "train": _write_split(root, "train", train),
        "test": _write_split(root, "test", test),
    }
    return _write_manifest(root, splits)


def _scenario_split_sha_mismatch(root: Path) -> Tuple[Path, str]:
    train = _split_bytes([_row("zeta prompt")])
    test = _split_bytes([_row("eta prompt", None)])
    splits = {
        "train": _write_split(root, "train", train),
        "test": _write_split(root, "test", test, declared_sha="0" * 64),
    }
    return _write_manifest(root, splits)


def _scenario_row_count_mismatch(root: Path) -> Tuple[Path, str]:
    train = _split_bytes([_row("theta prompt")])
    test = _split_bytes([_row("iota prompt", None)])
    splits = {
        "train": _write_split(root, "train", train),
        "test": _write_split(root, "test", test, declared_rows=7),
    }
    return _write_manifest(root, splits)


def _scenario_train_heldout_overlap(root: Path) -> Tuple[Path, str]:
    train = _split_bytes([_row("shared prompt")])
    test = _split_bytes([_row("shared prompt", None)])
    splits = {
        "train": _write_split(root, "train", train),
        "test": _write_split(root, "test", test),
    }
    return _write_manifest(root, splits)


def _scenario_duplicate_json_key(root: Path) -> Tuple[Path, str]:
    bad_line = b'{"messages":[{"role":"user","content":"kappa"}],"messages":[]}\n'
    train = _split_bytes([_row("lambda prompt")])
    splits = {
        "train": _write_split(root, "train", train),
        "test": _write_split(root, "test", bad_line),
    }
    return _write_manifest(root, splits)


def _scenario_path_escape(root: Path) -> Tuple[Path, str]:
    train = _split_bytes([_row("mu prompt")])
    test = _split_bytes([_row("nu prompt", None)])
    splits = {
        "train": _write_split(root, "train", train),
        "test": _write_split(root, "test", test, declared_path=".." + os.sep + "outside.jsonl"),
    }
    return _write_manifest(root, splits)


def _scenario_manifest_digest_mismatch(root: Path) -> Tuple[Path, str]:
    path, digest = _scenario_valid_disjoint(root)
    return path, "1" * 64 if digest != "1" * 64 else "2" * 64


def _scenario_bad_revision(root: Path) -> Tuple[Path, str]:
    return _scenario_valid_disjoint(root)


def _scenario_missing_heldout(root: Path) -> Tuple[Path, str]:
    train = _split_bytes([_row("xi prompt")])
    splits = {"train": _write_split(root, "train", train)}
    return _write_manifest(root, splits)


#: (name, builder, base_revision override) — deterministic order, 10 probes.
SCENARIOS: Tuple[Tuple[str, Any, Optional[str]], ...] = (
    ("valid_disjoint", _scenario_valid_disjoint, None),
    ("valid_with_assistant", _scenario_valid_with_assistant, None),
    ("split_sha_mismatch", _scenario_split_sha_mismatch, None),
    ("row_count_mismatch", _scenario_row_count_mismatch, None),
    ("train_heldout_overlap", _scenario_train_heldout_overlap, None),
    ("duplicate_json_key", _scenario_duplicate_json_key, None),
    ("path_escape", _scenario_path_escape, None),
    ("manifest_digest_mismatch", _scenario_manifest_digest_mismatch, None),
    ("bad_revision_zero", _scenario_bad_revision, "0" * 40),
    ("missing_heldout", _scenario_missing_heldout, None),
)


def _normalize_report(report: Dict[str, Any], manifest_path: Path) -> Dict[str, Any]:
    """Replace the machine-dependent absolute manifest path with its basename."""
    out = json.loads(canon(report).decode("utf-8"))
    out["manifest"]["path"] = Path(manifest_path).name
    return out


def run_probe(name: str, builder: Any, revision: Optional[str]) -> Dict[str, Any]:
    """Run one probe scenario in a fresh run-local dir; returns normalized report."""
    with tempfile.TemporaryDirectory(prefix=".portability-", dir=Path.cwd()) as tmp:
        root = Path(tmp)
        manifest_path, digest = builder(root)
        report = admit_corpus(
            manifest_path,
            manifest_sha256=digest,
            base_model=FIXED_BASE_MODEL,
            base_revision=revision or FIXED_BASE_REVISION,
            train_split=FIXED_TRAIN_SPLIT,
            heldout_splits=list(FIXED_HELDOUT_SPLITS),
        )
        return _normalize_report(report, manifest_path)


def build_reports() -> List[Dict[str, Any]]:
    """Run all 10 probes in deterministic order; kernel verdicts only."""
    return [run_probe(name, builder, rev) for name, builder, rev in SCENARIOS]


def parity_bytes(reports: List[Dict[str, Any]]) -> bytes:
    """Canonical bytes the parity digest is computed over."""
    return canon(reports)


def parity_digest(reports: List[Dict[str, Any]]) -> str:
    """SHA-256 hex of the canonical parity bytes."""
    return hashlib.sha256(parity_bytes(reports)).hexdigest()


def _raises_valueerror(fn: Any) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def verify_reports(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fail-closed re-verification: recompute every probe and require equality."""
    if len(reports) != len(SCENARIOS):
        raise ValueError("expected %d reports, got %d" % (len(SCENARIOS), len(reports)))
    recomputed = build_reports()
    for i, (got, want) in enumerate(zip(reports, recomputed)):
        if got != want:
            raise ValueError("probe %d (%s): recorded report drifted from kernel recompute"
                             % (i, SCENARIOS[i][0]))
        if got.get("schema") != REPORT_SCHEMA:
            raise ValueError("probe %d: unexpected report schema" % i)
        for flag in ("training_executed", "execution_authority", "publication_eligible"):
            if got.get(flag) is not False:
                raise ValueError("probe %d: %s must stay false (no manufactured green)" % (i, flag))
        if not isinstance(got.get("errors"), list):
            raise ValueError("probe %d: errors must be a bounded list" % i)
    return {
        "ok": True,
        "schema": PORTABILITY_SCHEMA,
        "checks": len(reports),
        "count": len(reports),
        "parity_digest": parity_digest(reports),
        "statuses": [r.get("status") for r in reports],
    }


def probe_engines() -> List[Tuple[str, bool]]:
    """Ten deterministic portability controls; each returns (name, passed)."""
    out: List[Tuple[str, bool]] = []

    def _pass(name: str, fn: Any) -> None:
        try:
            ok = bool(fn())
        except Exception:
            ok = False
        out.append((name, ok))

    _pass("canon_rejects_nan", lambda: _raises_valueerror(lambda: canon(float("nan"))))
    _pass("canon_rejects_inf", lambda: _raises_valueerror(lambda: canon(float("-inf"))))
    _pass("strict_loads_rejects_dup_keys", lambda: _raises_valueerror(lambda: strict_loads('{"a":1,"a":2}')))
    _pass("strict_loads_rejects_nan_constant", lambda: _raises_valueerror(lambda: strict_loads("NaN")))
    _pass("ten_probes_built", lambda: len(build_reports()) == len(SCENARIOS) == 10)
    _pass("parity_digest_deterministic", lambda: parity_digest(build_reports()) == parity_digest(build_reports()))
    _pass("verify_reports_fail_closed_ok", lambda: verify_reports(build_reports())["ok"] is True)
    _pass("no_execution_flags_true", lambda: all(
        r.get("training_executed") is False
        and r.get("execution_authority") is False
        and r.get("publication_eligible") is False
        for r in build_reports()
    ))
    _pass("schema_constants_untouched", lambda: all(
        r.get("schema") == REPORT_SCHEMA for r in build_reports()
    ))
    _pass("self_hash_stable", lambda: self_hash() == self_hash())
    return out


def probe_machine() -> Any:
    """A machine metric if honestly available, else the string UNAVAILABLE."""
    cpu = os.cpu_count()
    return cpu if isinstance(cpu, int) and cpu > 0 else "UNAVAILABLE"


def portability_report() -> Dict[str, Any]:
    """Full portability report for this run (reports hashed, not embedded)."""
    reports = build_reports()
    engines = probe_engines()
    return {
        "schema": PORTABILITY_SCHEMA,
        "module_relpath": self_relpath(),
        "self_hash": self_hash(),
        "production_admission": PRODUCTION_ADMISSION,
        "lambda_status": LAMBDA_STATUS,
        "unsigned_posture": UNSIGNED_POSTURE,
        "verdicts": verify_reports(reports),
        "probe_engines": [{"name": n, "passed": p} for n, p in engines],
        "probe_machine": probe_machine(),
    }


if __name__ == "__main__":
    print(canon(portability_report()).decode("utf-8"))
