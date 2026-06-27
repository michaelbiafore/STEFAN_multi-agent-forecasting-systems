# Minimal utils package for the workshop notebooks.
# Only utils.reproducibility is used here; the full ML4T utils package is not bundled.

# Load the repo-root .env (if present) so the notebooks and the `aia` system read
# the SAME config — one provider key + model choice drives both. We load it by
# ABSOLUTE path (repo root = two levels above this file) so it works no matter
# where `jupyter lab` was launched, then also honor a .env found by walking up
# from the cwd. Both are no-ops when there is no .env, so the offline floor is
# unaffected; load_dotenv does not override variables already in the environment.
try:
    from pathlib import Path

    from dotenv import find_dotenv, load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")  # repo-root .env, by path
    load_dotenv(find_dotenv(usecwd=True))                       # plus cwd-walk, if any
except ModuleNotFoundError:  # python-dotenv not installed → env-only, still fine
    pass
