"""Load secrets into the environment: .env locally, Colab Secrets in Colab, Kaggle Secrets on Kaggle.

Secrets are only read into os.environ. They are never printed, logged or written to disk.
On Kaggle: notebook editor > Add-ons > Secrets, add each name below and tick "attached" for the notebook.
"""

import os

from src.config import REPO_ROOT

SECRET_NAMES = ["HF_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "WANDB_API_KEY"]


def _colab_getter():
    try:
        from google.colab import userdata  # only inside a Colab kernel
    except ImportError:
        return None
    return userdata.get


def _kaggle_getter():
    try:
        from kaggle_secrets import UserSecretsClient  # only inside a Kaggle kernel
    except ImportError:
        return None
    return UserSecretsClient().get_secret


def load_secrets(names=SECRET_NAMES):
    """Fill missing secrets from .env (python-dotenv), Colab Secrets or Kaggle Secrets. Returns the names found."""
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env", override=False)
    except ImportError:
        pass  # python-dotenv is optional

    missing = [name for name in names if not os.environ.get(name)]
    for getter in (_colab_getter, _kaggle_getter):
        if not missing:
            break
        get = getter()
        if get is None:
            continue
        for name in missing:
            try:
                value = get(name)
            except Exception:  # secret not defined, not attached, or notebook access not granted
                continue
            if value:
                os.environ[name] = value.strip()
        missing = [name for name in names if not os.environ.get(name)]
    return [name for name in names if os.environ.get(name)]
