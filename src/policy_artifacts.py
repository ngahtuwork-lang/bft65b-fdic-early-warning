"""Location of the model and rule written by the validation stage."""
from pathlib import Path


def policy_directory(work):
    return Path(work) / 'historical_policy'
