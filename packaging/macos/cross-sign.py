"""Sign a staged macOS runtime and its launcher on Linux."""
import base64
import os
from pathlib import Path
import subprocess
import tempfile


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


def main():
    app = Path("dist/Kukkiri MLX.app")
    entitlements = Path(__file__).with_name("jit.entitlements")
    with tempfile.TemporaryDirectory() as temp:
        flags = signing_flags(Path(temp))
        # PySide wheels contain versioned framework directories without a Current link.
        for framework in sorted(app.rglob("*.framework"), reverse=True):
            if not framework.is_symlink():
                subprocess.run(["rcodesign", "sign", *flags, framework / "Versions/A"], check=True)
        # rcodesign traverses all remaining Mach-O files when signing the app.
        subprocess.run([
            "rcodesign", "sign", *flags,
            "--entitlements-xml-file", entitlements,
            "--entitlements-xml-file", f"Contents/Resources/bin/python3:{entitlements}",
            app,
        ], check=True)


if __name__ == "__main__":
    main()
