"""IFBench grading with the official checkers (pip install nvidia-ifbench==26.3, see the notebook).

Prompt-level strict accuracy: a response counts only if it follows every instruction in its prompt, checked
on the raw response as IFBench's evaluation_lib does. Without the package the questions are left unscored.
"""
import threading

LOCK = threading.Lock()
STATE = {}


def keep_installed_model():
    """The checkers install their spaCy model on every import, which ends the program where pip is missing."""
    import spacy.cli
    from spacy.util import is_package
    if is_package("en_core_web_sm"):
        spacy.cli.download = lambda *_, **__: None


def registry():
    with LOCK:
        if "dict" not in STATE:
            try:
                keep_installed_model()
                from ifbench import instructions_registry
                STATE["dict"] = instructions_registry.INSTRUCTION_DICT
            except ImportError:
                STATE["dict"] = None
                print("IFBench questions left unscored: pip install nvidia-ifbench==26.3", flush=True)
    return STATE["dict"]


def check(spec, response):
    """True if every instruction is followed, None if the IFBench checkers are not installed."""
    table = registry()
    if table is None:
        return None
    if not response.strip():
        return False
    for instruction_id, kwargs in zip(spec["ids"], spec["kwargs"]):
        rule = table[instruction_id](instruction_id)
        rule.build_description(**kwargs)
        args = rule.get_instruction_args()
        if args and "prompt" in args:
            rule.build_description(prompt=spec["prompt"])
        if not rule.check_following(response):
            return False
    return True
