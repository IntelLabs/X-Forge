"""An earlier abilities answer, cut to what checking it needs.

``x-forge abilities --mode verify`` hands one pass's answer to the next. A full answer is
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
                "name": str(item.get("name") or ""),  # whole: it is matched exactly
                "state": item.get("state"),
                "kind": item.get("kind"),
                "reference": item.get("reference"),
                "needs_weights": str(item.get("needs_weights") or "none")[:90],
                # A step count is a claim like any other: checked against its source line.
                "default_steps": item.get("default_steps"),
                "steps_source": item.get("steps_source"),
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


# The kinds a mode takes and returns -- one list for both sides, because a mode's output is
# another's input: a segmentation mode returns the mask an inpainting mode takes, a prompt
# enhancer the text a generator takes. The run's flags accept only these; a sweep row's
# kinds are read as these (``kind_of``).
KINDS = ("text", "image", "video", "audio", "mask")


def kind_of(word) -> str | None:
    """A sweep row's kind as one of KINDS, or None.

    The sweep writes kinds as free text, and one answer wrote "video (pose render)" and
    "video (face crops)" for Animate: compared as written, no mode matched (12-09). What the
    note adds is a role, which a kind does not carry, so the first word decides.
    """
    text = str(word).strip().lower()
    head = text.split("(", 1)[0].split(":", 1)[0].strip().split(" ", 1)[0] if text else ""
    aliases = {"prompt": "text", "sound": "audio", "speech": "audio", "picture": "image",
               "frames": "video", "clip": "video"}  # fmt: skip
    head = aliases.get(head, head)
    return head if head in KINDS else None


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


def checked_outputs(a) -> list[str]:
    """The output kinds whose artifact the patch check requires.

    The declared ones, all of them. Of the derived ones only the picture: a run that did not
    declare text gets it by default (it is not a vision run), and its generate.sh was never
    asked for an ``output.txt``.
    """
    if getattr(a, "output_kind", None):
        return output_kinds(a)
    return [k for k in output_kinds(a) if k != "text"]


def _kinds(row, field) -> set[str]:
    # Read as KINDS, a note in brackets dropped (kind_of). "text" is a prompt, which every
    # mode here takes, so it never distinguishes two inputs -- but a mode that returns text
    # returns something the others do not, so outputs keep it.
    got = {k for k in map(kind_of, row.get(field) or []) if k}
    return got if field == "outputs" else got - {"text"}


def _chosen_by_inputs(row) -> bool:
    return str(row.get("kind")) not in ("control", "tooling")


def _match(answer: dict, inputs, outputs, exact_outputs: bool):
    """(every row, the rows that take these inputs and return these outputs, need).

    ``need(row)``: how many of the given inputs the row *requires* -- the measure of how
    specific a match is.
    """
    rows = [r for r in answer.get("abilities") or [] if isinstance(r, dict)]
    want_in, want_out = set(inputs) - {"text"}, set(outputs)

    def takes(row) -> bool:
        got = _kinds(row, "outputs")
        if want_out and (got != want_out if exact_outputs else not want_out <= got):
            return False
        accepted = _kinds(row, "inputs")
        if row.get("required_inputs") is None:
            return accepted == want_in
        required = _kinds(row, "required_inputs")
        return required <= want_in <= (accepted | required)

    def need(row) -> int:
        # A row that does not say what it requires was matched exactly, so everything it
        # lists counts as required -- the same reading, kept consistent here.
        field = "inputs" if row.get("required_inputs") is None else "required_inputs"
        return len(_kinds(row, field) & want_in)

    return rows, [r for r in rows if _chosen_by_inputs(r) and takes(r)], need


def fits(answer: dict, inputs, outputs, exact_outputs: bool = False) -> list[dict]:
    """Every mode that takes these input kinds and returns these output kinds, served or not.

    The run does not choose among them: two modes with the same kinds differ in what the
    kinds do not carry (a re-dub and a continuation both take a video and return video and
    sound), so the person running it names one (``--mode``). The most specific come first --
    those that require most of what was given -- then the not-served ones, by rank.
    """
    _, matched, need = _match(answer, inputs, outputs, exact_outputs)
    rank = {"absent": 0, "fallback": 1, "partial": 1, "served": 2}
    return sorted(matched, key=lambda r: (-need(r), rank.get(str(r.get("state")), 3),
                                          r.get("rank") or 99))  # fmt: skip


def describe(row: dict) -> str:
    """One line for a mode: its name, whether the framework serves it, its kinds and what it is."""
    req = sorted(_kinds(row, "required_inputs")) if row.get("required_inputs") is not None else None
    acc = sorted(_kinds(row, "inputs"))
    takes = ", ".join(acc) or "text only"
    if req is not None and set(req) != set(acc):
        takes += f" (requires {', '.join(req) or 'nothing but text'})"
    line = (f"{row.get('name')} [{row.get('state', '?')}] takes {takes}; returns "
            f"{', '.join(sorted(_kinds(row, 'outputs'))) or '?'}")  # fmt: skip
    return line + (f"\n      {row['description']}" if row.get("description") else "")


def _sort_name(name) -> str:
    """A mode's name without its ``[arg=value]`` part: one entry point sorts as one name."""
    parsed = parse_name(name)
    return f"{parsed[0]}:{parsed[1]}" if parsed else str(name or "")


def baseline_candidates(answer: dict, row: dict) -> list[str]:
    """The served modes that could be the baseline of the ability in ``row``, best first.

    The baseline is a mode the framework already serves, run on the framework and on the
    reference, to measure how far the two already differ before the port. It used to be the
    one the sweep wrote in ``extends``; two sweeps of the same model named two (a two-stage
    and a distilled pipeline), one of which cannot run on the card, so the same port passed
    once and failed once. Here the code chooses, by one rule, from the sweep's facts:

      - served by the framework's own code (state "served"; a mode it only hands to its
        fallback library is "fallback" and never a baseline: that would compare the
        reference with itself), found in the framework, a mode, not a control or an output
        option;
      - no weights beyond the ones loaded (``needs_weights`` "none");
      - the same output kinds as the ability;
      - inputs the ability also takes (it is the ability minus what it adds);
      - most inputs in common first, then by name without ``[arg=value]``, then the full name.

    The check runs them in this order and takes the first that runs (``--baseline-mode``).
    """
    want_out = _kinds(row, "outputs")
    want_in = _kinds(row, "inputs")
    me = str(row.get("name") or "")
    found = []
    for r in answer.get("abilities") or []:
        if not isinstance(r, dict) or not r.get("name") or str(r["name"]) == me:
            continue
        if r.get("state") != "served" or r.get("kind") != "mode":
            continue
        if str(r.get("found_in") or "") not in ("both", "target"):
            continue
        if not str(r.get("needs_weights") or "none").strip().lower().startswith("none"):
            continue
        if _kinds(r, "outputs") != want_out:
            continue
        takes = _kinds(r, "required_inputs") | _kinds(r, "inputs")
        if not _kinds(r, "required_inputs") <= want_in:
            continue
        found.append((-len(takes & want_in), _sort_name(r["name"]), str(r["name"])))
    return [name for *_, name in sorted(set(found))]


def select(
    answer: dict, inputs: list[str], outputs: list[str], exact_outputs: bool = False
) -> tuple[dict | None, str]:
    """(the ability a run is asking for, why) from what it gives and expects.

    The kinds decide it, not a name: a run handed a sound file and expecting video is asking
    for the audio-driven mode, and a run handed nothing is asking for the plain one. This is
    a lookup over each row's inputs and outputs, so the choice is reproducible and can be
    overridden by naming an ability outright.

    A mode matches when everything it *requires* was given and everything given is
    something it *accepts*. Exact equality is not enough: audio-to-video also accepts a
    first-frame image, so it lists {audio, image}, and a run handing in only a sound file is
    still asking for it -- the first clean end-to-end run stopped here for exactly that.
    Superset matching alone is not enough either: re-dubbing and retaking accept audio too,
    but require a video. So the row says which inputs are required (``required_inputs``);
    a row that does not falls back to exact equality, the only safe reading without it.

    Among the matches, the one whose *required* inputs cover most of what was given wins: a
    chunking option accepts a sound file because the mode it modifies does, while
    audio-to-video *requires* one, and the run that hands in a sound is asking for the second.
    Filtering by kind instead was tried and is wrong: a standalone upscale is a ``scale`` row
    and is still a mode a run asks for by handing in a video. A ``control`` or ``tooling`` row
    is never chosen by inputs -- a knob changes how a mode runs, not what it takes.

    Outputs: what a run *declares* (``--output-kind``) is what it delivers, so it matches
    exactly -- a mode returning video and audio does not serve a request for audio alone,
    and under "at least" the SGLang text-to-audio run was told the plain video mode already
    served it (12-09). What is only *derived* (video, from a frame count) says nothing about
    sound, so it matches any mode that returns at least that (``exact_outputs=False``).

    An ambiguous match is not resolved by rank: two modes that take the same kinds differ in
    something the kinds do not carry, and picking the higher-ranked one would silently build
    the wrong one. It returns no ability and says which rows tied.
    """
    rows, matched, need = _match(answer, inputs, outputs, exact_outputs)
    if not rows:
        return None, "the answer holds no abilities"
    want_in, want_out = set(inputs) - {"text"}, set(outputs)
    kinds, chosen_by_inputs = _kinds, _chosen_by_inputs

    # A mode already served that accepts what was given is the answer: porting another mode
    # that happens to require it too (keyframes, for a single still) would build what the
    # run did not need. Naming an ability outright still overrides this.
    served = [r for r in matched if r.get("state") == "served"]
    if served:
        return None, (f"{served[0].get('name')} already serves "
                      f"{sorted(want_in) or 'nothing'} -> {sorted(want_out)}: capture it, "
                      "there is nothing to port")  # fmt: skip
    # Among the absent: a row that requires none of what was given is an option of some
    # mode that merely accepts those inputs -- given an image and a video, a "chunked long
    # output" knob matched alone and would have been ported. Drop those, then the most
    # specific mode wins.
    if want_in:
        matched = [r for r in matched if need(r) > 0]
    if matched:
        best = max(need(r) for r in matched)
        matched = [r for r in matched if need(r) == best]
    if not matched:
        offered = sorted({",".join(sorted(kinds(r, "inputs"))) or "nothing"
                          for r in rows if chosen_by_inputs(r)})  # fmt: skip
        modes = "; ".join(offered)
        hint = (
            ""
            if any(r.get("required_inputs") is not None for r in rows)
            else " -- and no row says which of its inputs are required, so only an exact "
            "match could be read; a sweep that records required_inputs resolves this"
        )
        unread = sorted({str(w) for r in rows for f in ("inputs", "required_inputs", "outputs")
                         for w in r.get(f) or [] if kind_of(w) is None})  # fmt: skip
        if unread:
            hint += (f"; the answer names kinds that are none of {', '.join(KINDS)} and were "
                     f"not read: {', '.join(unread)}")  # fmt: skip
        return None, (f"no ability takes {sorted(want_in) or 'nothing'} and returns "
                      f"{sorted(want_out)}; the answer's modes take: {modes}{hint}")  # fmt: skip
    if len(matched) > 1:
        names = ", ".join(str(r.get("name")) for r in matched)
        return None, (f"{len(matched)} abilities take {sorted(want_in) or 'nothing'} and "
                      f"return {sorted(want_out)} -- name the one you mean: {names}")  # fmt: skip
    row = matched[0]
    return row, (f"it is the only absent mode that requires no more than "
                 f"{sorted(want_in) or 'nothing'}, accepts all of it, and returns "
                 f"{sorted(want_out)}")  # fmt: skip


# A mode's name is its entry point in code, so two sweeps of the same trees write the same
# name and a run can name it ahead of time (a Slurm test, --mode). What a mode is for, in
# words, goes in "description", which is shown and never matched.
#   <module>:<Symbol>[<arg>=<value>,...]
#   module  the dotted import path of the file that DEFINES the symbol (not a re-export)
#   Symbol  the class whose call runs the mode (diffusers __call__), or Class.method when a
#           method does (WanS2V.generate), or a module-level function
#   [...]   only when one entry point runs several modes: the argument(s) that select it
NAME_RE = re.compile(
    r"^(?P<module>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*):(?P<symbol>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)"
    r"(?:\[(?P<args>[^\[\]]+)\])?$"
)


def parse_name(name) -> tuple[str, str, dict[str, str]] | None:
    """(module, symbol, {arg: value}) of a mode name, or None when it is not one."""
    m = NAME_RE.match(str(name or "").strip())
    if not m:
        return None
    args = {}
    for part in (m["args"] or "").split(","):
        if part.strip():
            key, eq, value = part.partition("=")
            if not eq or not key.strip().isidentifier() or not value.strip():
                return None
            args[key.strip()] = value.strip()
    return m["module"], m["symbol"], args


def _module_file(module: str, roots) -> object:
    """The .py file that defines ``module`` under one of ``roots``, or None."""
    from pathlib import Path

    parts = module.split(".")
    tails = (Path(*parts).with_suffix(".py"), Path(*parts) / "__init__.py")
    for root in map(Path, roots):
        for tail in tails:
            if (root / tail).is_file():
                return root / tail
        if not root.is_dir():
            continue
        # A tree with a src layout (packages/<x>/src/<pkg>/...): search for the tail.
        pattern = f"{parts[-1]}.py" if len(parts) else ""
        for hit in root.rglob(pattern):
            if ".git" not in hit.parts and str(hit).endswith(str(tails[0])):
                return hit
        for hit in root.rglob("__init__.py"):
            if ".git" not in hit.parts and str(hit).endswith(str(tails[1])):
                return hit
    return None


def _class_body(text: str, cls: str) -> str | None:
    """The source of top-level class ``cls`` in ``text``, or None when it is not a class."""
    m = re.search(rf"^class\s+{re.escape(cls)}\b.*$", text, re.M)
    if not m:
        return None
    end = re.search(r"^(?:class|def|async\s+def|@)\S*", text[m.end() :], re.M)
    return text[m.end() : m.end() + end.start()] if end else text[m.end() :]


def name_problems(answer: dict, roots) -> list[str]:
    """What is wrong with the mode names of a sweep answer, against the trees it read.

    Every row a run can name (not a control or tooling row) must be named by the rule above,
    the module must be a file under one of ``roots``, the symbol must be defined there, each
    selecting argument must appear in that file, and no two rows may share a name. An
    ``extends`` must name a row. Empty when the answer passes.
    """
    rows = [r for r in answer.get("abilities") or [] if isinstance(r, dict)]
    problems, seen = [], {}
    files: dict[str, object] = {}
    for r in rows:
        if not _chosen_by_inputs(r):
            continue
        name = str(r.get("name") or "")
        got = parse_name(name)
        if got is None:
            problems.append(f"{name!r}: not <module>:<Symbol>[arg=value]")
            continue
        module, symbol, args = got
        if module not in files:
            files[module] = _module_file(module, roots)
        path = files[module]
        if path is None:
            problems.append(f"{name}: no file for module {module} in {', '.join(map(str, roots))}")
            continue
        text = path.read_text(errors="replace")
        cls, _, meth = symbol.partition(".")
        if meth:
            ok = re.search(rf"^class\s+{re.escape(cls)}\b", text, re.M) and re.search(
                rf"^\s+(?:async\s+)?def\s+{re.escape(meth)}\b", text, re.M
            )
        else:
            ok = re.search(rf"^(?:class|def|async\s+def)\s+{re.escape(symbol)}\b", text, re.M)
            body = _class_body(text, symbol)
            if ok and body is not None and not re.search(r"^\s+def\s+__call__\b", body, re.M):
                problems.append(f"{name}: {symbol} has no __call__ here, so calling it does not run "
                                f"the mode -- name the method that does ({symbol}.<method>)")  # fmt: skip
                continue
        if not ok:
            problems.append(f"{name}: {symbol} is not defined in {path} (name the module that "
                            "defines it, not one that imports it)")  # fmt: skip
        for key in args:
            if not re.search(rf"\b{re.escape(key)}\b", text):
                problems.append(f"{name}: the selecting argument {key} is not in {path}")
        if name in seen:
            problems.append(f"{name}: two rows have this name -- one entry point that runs "
                            "two modes needs the argument that selects each, in [...]")  # fmt: skip
        seen[name] = r
    names = {str(r.get("name")) for r in rows}
    for r in rows:
        ext = r.get("extends")
        if ext and str(ext) not in names:
            problems.append(f"{r.get('name')}: extends {ext!r}, which is no row's name")
    return problems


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


def diagnosis_problems(d: dict, roots, inspected: dict | None = None,
                       since: float | None = None) -> list[str]:  # fmt: skip
    """Why a diagnose answer cannot be acted on; empty when it can.

    Its verdict is "pass", "unproven" or "fail", with a cause 1-5 that fits it: "pass" only
    for 1-3 (rounding, the arms' setups, run-to-run spread), "unproven" only for 5 (no
    defect found, the cause not measured). It says where the gap is and what it saw. It
    rests on a test it ran itself: the deciding test is listed, "by": "diagnosis", with
    measured numbers and an output file that exists under one of ``roots`` -- the judge's
    saved results may be among its tests, but the judge is what is being checked. And
    "unproven" stands only where ``inspected`` (inspect/summary.json) found no structure in
    the gap: a shift, an offset or a gap in one place is a lead, not a look-alike.

    ``since``: when the diagnose session started. Given, the deciding test's output must have
    been written after it -- a file the judge or the check left in the port's folder exists
    too, and is the judge's result, not a test the diagnosis ran. An output outside
    ``roots`` never counts.
    """
    from pathlib import Path

    if not isinstance(d, dict):
        return ["the diagnosis is not a JSON object"]
    out = []
    verdict, cause = d.get("verdict"), str(d.get("cause") or "")
    fits = {"pass": ("1", "2", "3"), "unproven": ("5",), "fail": ("4", "5")}
    if verdict not in fits:
        out.append(f"verdict {verdict!r} is not 'pass', 'unproven' or 'fail'")
    elif cause not in fits[verdict]:
        out.append(f"cause {cause!r} does not fit verdict {verdict!r} (it takes "
                   f"{' or '.join(fits[verdict])})")  # fmt: skip
    for key in ("where", "seen", "why"):
        if not str(d.get(key) or "").strip():
            out.append(f"no {key!r}")
    if verdict == "unproven" and (inspected or {}).get("structured"):
        out.append("unproven needs a gap with no structure, and inspect/summary.json found "
                   f"some: {'; '.join(_structure(inspected))}")  # fmt: skip
    unread = sorted(n for n, o in ((inspected or {}).get("outputs") or {}).items()
                    if isinstance(o, dict) and "uninspected" in o)  # fmt: skip
    if verdict == "unproven" and unread:
        # "No structure" over outputs inspect could not read is no finding at all.
        out.append(f"unproven needs a gap with no structure, and inspect/summary.json could "
                   f"not look at {', '.join(unread)}")  # fmt: skip
    tests = [t for t in d.get("tests") or [] if isinstance(t, dict)]
    deciding = [t for t in tests if t.get("id") == d.get("deciding_test")]
    if not deciding:
        return [*out, f"the deciding test {d.get('deciding_test')!r} is not among its tests"]
    t = deciding[0]
    if t.get("by") != "diagnosis":
        out.append(f"the deciding test {t['id']!r} is by {t.get('by')!r}: the diagnosis must "
                   "run the test its verdict rests on itself")  # fmt: skip
    if not isinstance(t.get("numbers"), dict) or not t["numbers"]:
        out.append(f"the deciding test {t['id']!r} records no measured numbers")
    where = str(t.get("output") or "")
    bases = [Path(r).resolve() for r in roots]
    hits = [p for p in ((b / where).resolve() for b in bases) if where and p.exists()
            and any(p == b or b in p.parents for b in bases)]  # fmt: skip
    if not hits:
        out.append(f"the deciding test's output {where!r} does not exist under "
                   f"{', '.join(map(str, roots))}")  # fmt: skip
    elif since is not None and not any(_written_since(p, since) for p in hits):
        out.append(f"the deciding test's output {where!r} was written before this diagnosis "
                   "started: it is an earlier result, not a test the diagnosis ran")  # fmt: skip
    return out


def _written_since(p, since: float, slack: float = 2.0) -> bool:
    """Whether ``p`` (a file, or any file in a folder) was modified at or after ``since``,
    allowing ``slack`` seconds for a file system's coarse timestamps."""
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return any(f.stat().st_mtime >= since - slack for f in files)


def _structure(inspected: dict) -> list[str]:
    """The structure inspect/summary.json found, as short reasons."""
    try:
        from x_forge.frontend.inspect_arms import structured

        return structured(inspected) or ["structured"]
    except ImportError:
        return ["structured"]
