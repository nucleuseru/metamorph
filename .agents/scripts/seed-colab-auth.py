"""Seed google-colab-cli's keyring from COLAB_CLI_REFRESH_TOKEN or COLAB_CLI_TOKEN_JSON."""

from importlib import resources
import json
import os
import sys

from colab_cli.auth import KEYRING_SERVICE_NAME, KEYRING_USERNAME, PUBLIC_SCOPES
import keyring


def main() -> None:
    if keyring.get_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME):
        return

    token_json = os.environ.get("COLAB_CLI_TOKEN_JSON", "").strip()
    refresh_token = os.environ.get("COLAB_CLI_REFRESH_TOKEN", "").strip()

    if not token_json and refresh_token:
        cfg = json.loads(
            resources.files("colab_cli").joinpath("oauth_config.json").read_text()
        )["installed"]
        token_json = json.dumps(
            {
                "token": None,
                "refresh_token": refresh_token,
                "token_uri": cfg["token_uri"],
                "client_id": cfg["client_id"],
                "client_secret": cfg["client_secret"],
                "scopes": PUBLIC_SCOPES,
            }
        )

    if token_json:
        keyring.set_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME, token_json)


if __name__ == "__main__":
    sys.exit(main())
