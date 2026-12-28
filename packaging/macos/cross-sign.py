"""Sign a staged macOS runtime and its launcher on Linux."""
import base64
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile

from runtime_package import split_runtime


def signing_flags(directory):
    if not os.getenv("RELEASE_TAG"):
        return []
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.serialization import pkcs12
    from cryptography.x509.oid import NameOID

    key, cert, _ = pkcs12.load_key_and_certificates(
        base64.b64decode(os.environ.pop("MACOS_CERTIFICATE_BASE64")),
        os.environ.pop("MACOS_CERTIFICATE_PASSWORD").encode(),
    )
    teams = cert.subject.get_attributes_for_oid(NameOID.ORGANIZATIONAL_UNIT_NAME)
    if [attr.value for attr in teams] != [os.environ["APPLE_TEAM_ID"]]:
        raise ValueError("Signing identity does not match APPLE_TEAM_ID")
    pem = directory / "identity.pem"
    pem.write_bytes(cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ))
    return ["--for-notarization", "--pem-file", pem]


def native_files(root):
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        with path.open("rb") as f:
            magic = f.read(4)
        if magic == b"\x7fELF":
            raise ValueError(f"Linux binary in macOS bundle: {path}")
        if magic in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
            if "Mach-O" in subprocess.check_output(["file", "-b", path], text=True):
                yield path


def main():
    app = Path("dist/Kukkiri MLX.app")
    resources = app / "Contents/Resources"
    python = resources / "bin/python3"
    entitlements = Path(__file__).with_name("jit.entitlements")
    with tempfile.TemporaryDirectory() as temp:
        flags = signing_flags(Path(temp))

        def sign(path):
            extra = ["--entitlements-xml-file", entitlements] if flags and path in (app, python) else []
            subprocess.run(["rcodesign", "sign", *flags, *extra, path], check=True)

        # The launcher is signed with the bundle after the runtime hash is pinned.
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(sign, native_files(resources)))
        for framework in sorted(resources.rglob("*.framework"), reverse=True):
            if not framework.is_symlink():
                sign(framework)
        split_runtime(app, portable=True)
        sign(app)


if __name__ == "__main__":
    main()
