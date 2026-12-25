"""adbreak-ml: train, score and install the model, on the inputs `adbreak features` computes.

    uv run adbreak-ml evaluate       # every recording by models that never saw it (after labelling); written as sources
    uv run adbreak-ml export DIR     # the model for Rust (adbreak-model): model.json and a test vector
    uv run adbreak-ml intermissions  # how well intermissions are found, by cross-validation; writes nothing
    uv run adbreak-ml around         # how well the filler around breaks is found, by cross-validation; writes nothing
    uv run adbreak-ml learning-curve # how the score grows with recordings
    uv run adbreak-ml history        # the kept models; install --version V puts one back
"""

import argparse
import json
import warnings

from .data import recordings


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(prog="adbreak-ml")
    ap.add_argument("command", choices=["evaluate", "export", "learning-curve", "intermissions", "around", "history", "install"])
    ap.add_argument("out", nargs="?", default=None, help="the model directory (default: ADBREAK_MODEL_DIR, or model/ beside the database)")
    ap.add_argument("--version", help="install: which kept model (see history)")
    ap.add_argument("--note", default="", help="export: what changed in this model, shown beside its name")
    ap.add_argument("--name", default="", help="export: the name's first part instead of adbreak-0.<number> (the size is added)")
    ap.add_argument("--only", action="append", default=[], help="evaluate: just these recordings (repeatable)")
    a = ap.parse_args()
    from .data import MODEL

    a.out = a.out or str(MODEL)
    from . import runs

    # Training commands are recorded as runs (or report into the app's run).
    if a.command in ("evaluate", "export", "learning-curve", "install"):
        runs.start(a.command, a.note)
        try:
            _command(a)
        except BaseException as e:
            runs.finish(f"{type(e).__name__}: {e}" if not isinstance(e, KeyboardInterrupt) else "interrupted")
            raise
        runs.finish()
        return
    _command(a)


def _command(a) -> None:
    if a.command in ("history", "install"):
        from pathlib import Path

        from . import history

        out = Path(a.out)
        if a.command == "install":
            if not a.version:
                raise SystemExit("install needs --version (see adbreak-ml history)")
            history.install(out, a.version)
        else:
            installed = json.loads((out / "model-info.json").read_text()).get("version") if (out / "model-info.json").is_file() else None
            for i in history.entries(out):
                print(f"{i.get('name') or 'model ' + str(i.get('number', '?')):>18}  {i['version']}  {i.get('exported_at', '')}  {len(i.get('trained_on', []))} recordings  {i.get('note', '')}")
            print(f"installed: {installed}")
        return
    recs = [r for r in recordings() if r.media.is_file()]
    if a.command == "export":
        from pathlib import Path

        from . import export

        export.export([r for r in recs if r.labels], Path(a.out), note=a.note, name=a.name)
    elif a.command == "evaluate":
        from . import export

        export.evaluate(recs, only=set(a.only) or None)
    elif a.command == "intermissions":
        from . import export

        export.evaluate_intermissions([r for r in recs if r.labels])
    elif a.command == "around":
        from . import around

        around.evaluate([r for r in recs if r.labels])
    elif a.command == "learning-curve":
        from pathlib import Path

        from . import learning_curve

        learning_curve.run([r for r in recs if r.labels], Path(a.out))
