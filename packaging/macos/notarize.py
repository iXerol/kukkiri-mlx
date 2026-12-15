"""Submit an already signed macOS archive to the Apple Notary API."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import boto3
from botocore.config import Config
import jwt


API = "https://appstoreconnect.apple.com/notary/v2/submissions"


def notary_request(path="", payload=None):
    now = int(time.time())
    token = jwt.encode(
        {"iss": os.environ["ASC_ISSUER_ID"], "iat": now, "exp": now + 300, "aud": "appstoreconnect-v1"},
        os.environ["ASC_PRIVATE_KEY"],
        algorithm="ES256",
        headers={"kid": os.environ["ASC_KEY_ID"]},
    )
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    data = json.dumps(payload).encode() if payload is not None else None
    with urlopen(Request(API + path, data=data, headers=headers), timeout=60) as response:
        return json.load(response)["data"]


def notarize(archive):
    with archive.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    submission = notary_request(payload={"submissionName": archive.name, "sha256": sha256})
    submission_id = submission["id"]
    attrs = submission["attributes"]
    print(f"Apple notarization submission: {submission_id}", flush=True)
    s3 = boto3.client(
        "s3",
        aws_access_key_id=attrs["awsAccessKeyId"],
        aws_secret_access_key=attrs["awsSecretAccessKey"],
        aws_session_token=attrs["awsSessionToken"],
        config=Config(s3={"use_accelerate_endpoint": True}),
    )
    s3.upload_file(str(archive), attrs["bucket"], attrs["object"])

    deadline = time.monotonic() + 60 * 60
    while time.monotonic() < deadline:
        status = notary_request(f"/{submission_id}")["attributes"]["status"]
        if status == "In Progress":
            time.sleep(30)
            continue

        print(f"Apple notarization status: {status}", flush=True)
        # The log URL carries temporary credentials. Print only the log content.
        try:
            log_url = notary_request(f"/{submission_id}/logs")["attributes"]["developerLogUrl"]
            with urlopen(log_url, timeout=60) as response:
                print(json.dumps(json.load(response), indent=2))
        except (OSError, ValueError, KeyError):
            print("The Apple notarization log could not be retrieved.", file=sys.stderr)
        if status != "Accepted":
            sys.exit(f"Apple did not accept submission {submission_id}.")
        return
    sys.exit(f"Timed out waiting for Apple notarization of {submission_id}.")


if __name__ == "__main__":
    try:
        notarize(Path(sys.argv[1]))
    except HTTPError as error:
        sys.exit(f"The Apple Notary API returned HTTP {error.code}.")
