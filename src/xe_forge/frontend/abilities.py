"""An earlier abilities answer, cut to what checking it needs.

``xe-forge abilities --mode verify`` hands one pass's answer to the next. A full answer is
prose -- rows whose ``evidence`` argues each case -- and handing that back verbatim cost 4.5x
the wall clock of the pass that produced it: 44 kB riding in context on every model call, for
the same hundred tool calls. Checking a row needs its claim and the lines it cited, not the
argument, so this keeps those and drops the prose.
"""

from __future__ import annotations

import re

_REF = re.compile(r"[\w./-]+\.(?:py|md|json|ya?ml):\d+(?:[-,]\d+)*")


def digest(answer: dict, *, max_refs: int = 6) -> dict:
    """An earlier answer, cut to what checking it needs.

    A full answer is prose: 20 rows whose ``evidence`` argues the case. Handing that back
    verbatim cost 4.5x the wall clock of the pass that produced it -- 44 kB carried on every
    model call, for the same hundred tool calls. Checking a row needs its claim and the lines
    it cited, not the argument, so the lines are extracted and the prose dropped.
    """
    rows = []
    for item in answer.get("abilities") or []:
        if not isinstance(item, dict):
            continue
        refs = _REF.findall(str(item.get("evidence") or ""))
        refs += [str(s) for s in item.get("target_seams") or []]
        seen: list[str] = []
        for ref in refs:
            if ref not in seen:
                seen.append(ref)
        rows.append(
            {
                "name": str(item.get("name") or "")[:90],
                "state": item.get("state"),
                "kind": item.get("kind"),
                "reference": item.get("reference"),
                "needs_weights": str(item.get("needs_weights") or "none")[:90],
                "cited": seen[:max_refs],
            }
        )
    return {
        "rows": rows,
        "pick": answer.get("pick"),
        "unsettled": [str(s)[:120] for s in answer.get("unsettled") or []],
    }


def merge(sweep: dict, verify: dict) -> dict:
    """A swept list with a verification applied to it.

    Two runs, two files, and nothing joining them leaves the corrected list existing only in
    a reader's head: the sweep still says served where the check found otherwise. Joining is
    mechanical -- the verdicts are per row and carry what the cited lines actually say -- so
    it is done here rather than by a third agent.

    A row the check corrected keeps the sweep's evidence and gains ``was``; ``state`` is not
    rewritten from the check's prose, because a verdict says *that* the claim was wrong, not
    what the new state is. ``checked`` carries the verdict so a reader sorts on it, and
    ``citations_suspect`` marks a row whose conclusion stood on lines that do not support it
    -- the next step reads those lines, so it has to know.
    """
    verdicts = {
        str(row.get("name")): row for row in verify.get("checked") or [] if isinstance(row, dict)
    }
    rows = []
    for item in sweep.get("abilities") or []:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        got = verdicts.get(str(item.get("name")))
        if got is None:
            # Not a failure: a sweep and a check of an older list need not hold the same rows.
            row["checked"] = "unchecked"
        else:
            row["checked"] = got.get("verdict") or "unchecked"
            if got.get("cited_ok") is False:
                row["citations_suspect"] = True
            if got.get("verdict") == "corrected":
                row["was"] = got.get("was")
                row["correction"] = got.get("is")
        rows.append(row)
    unmatched = [n for n in verdicts if n not in {str(r.get("name")) for r in rows}]
    return {
        **{k: v for k, v in sweep.items() if k != "abilities"},
        "abilities": rows,
        "checked_rows_not_in_sweep": sorted(unmatched),
    }


def output_kinds(a) -> list[str]:
    """What this run expects back, declared or derived.

    Derived rather than required, because a vision run already says enough to be unambiguous
    about the picture side: one frame is an image, several are a video. What cannot be
    derived is sound -- a model that emits it alongside video emits the same frames either
    way -- so a run that wants the audio judged has to say so.
    """
    declared = [str(k) for k in getattr(a, "output_kind", None) or []]
    if declared:
        return declared
    if getattr(a, "workload", None) != "vision":
        return ["text"]
    return ["image" if int(getattr(a, "frames", 1) or 1) <= 1 else "video"]


def select(answer: dict, inputs: list[str], outputs: list[str]) -> tuple[dict | None, str]:
    """(the ability a run is asking for, why) from what it gives and expects.

    The kinds decide it, not a name: a run handed a sound file and expecting video is asking
    for the audio-driven mode, and a run handed nothing is asking for the plain one. This is
    a lookup over ``inputs``/``outputs`` of the rows, so the choice is reproducible and can
    be overridden by naming an ability outright.

    An ambiguous match is not resolved by rank: two modes that take the same kinds differ in
    something the kinds do not carry, and picking the higher-ranked one would silently build
    the wrong one. It returns no ability and says which rows tied.
    """
    rows = [r for r in answer.get("abilities") or [] if isinstance(r, dict)]
    if not rows:
        return None, "the answer holds no abilities"
    want_in, want_out = set(inputs), set(outputs)

    def kinds(row, field):
        # "text" is a prompt, which every mode here takes; it never distinguishes two modes.
        return {str(k).lower() for k in row.get(field) or []} - {"text", "prompt", "none"}

    matched = [
        r for r in rows
        if kinds(r, "inputs") == want_in and (not want_out or want_out <= kinds(r, "outputs"))
    ]  # fmt: skip
    if not matched:
        offered = sorted({",".join(sorted(kinds(r, "inputs"))) or "nothing" for r in rows})
        modes = "; ".join(offered)
        return None, (f"no ability takes {sorted(want_in) or 'nothing'} and returns "
                      f"{sorted(want_out)}; the answer's modes take: {modes}")  # fmt: skip
    served = [r for r in matched if r.get("state") == "served"]
    if served:
        return None, (f"{served[0].get('name')} already serves "
                      f"{sorted(want_in) or 'nothing'} -> {sorted(want_out)}: capture it, "
                      "there is nothing to port")  # fmt: skip
    if len(matched) > 1:
        names = ", ".join(str(r.get("name")) for r in matched)
        return None, (f"{len(matched)} abilities take {sorted(want_in) or 'nothing'} and "
                      f"return {sorted(want_out)} -- name the one you mean: {names}")  # fmt: skip
    row = matched[0]
    return row, (f"it is the only absent ability taking {sorted(want_in) or 'nothing'} and "
                 f"returning {sorted(want_out)}")  # fmt: skip


def cache_path(cache, model: str, framework: str, target: str, reference: str) -> object:
    """Where one (model, framework, target, reference) answer lives.

    An answer is a reading of two trees, not a measurement of a device: it holds while those
    trees do. So the sweep costs once per model rather than once per run -- it takes about as
    long as a capture, and a run that paid it on every workload would spend its time reading
    code it already read. The target and reference enter the key by their commit where they
    are checkouts, so a pull invalidates the answer rather than silently keeping it.
    """
    import hashlib
    from pathlib import Path

    def stamp(tree: str) -> str:
        import subprocess

        if not tree:
            return "none"
        head = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"],
                              capture_output=True, text=True)  # fmt: skip
        return head.stdout.strip()[:12] if head.returncode == 0 else "dirty"

    key = "|".join([model, framework, target, stamp(target), reference, stamp(reference)])
    name = hashlib.sha256(key.encode()).hexdigest()[:16]
    return Path(cache) / "abilities" / f"{name}.json"
