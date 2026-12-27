# macOS releases

The [release workflow](../../.github/workflows/macos-release.yml) builds the Qt app on
`ubuntu-latest`. Zig compiles the C launcher using its Darwin libc support. The build
selects macOS ARM64 Python wheels, stages FFmpeg through the pinned Homebrew helper
from [macos-cross-action](https://github.com/ShintoKosei/macos-cross-action), and
rewrites library paths with LLVM. This path does not download Xcode or an Apple SDK.

Use **Actions → macOS release → Run workflow** for an ad hoc build without Apple
credentials. Download the `macOS-arm64` artifact and extract the app ZIP using
Archive Utility or `ditto -x -k` to preserve the bundle.

Publishing a GitHub Release on this fork signs the bundle with Developer ID,
submits it through the Apple Notary API, staples the accepted ticket and attaches
`Kukkiri-MLX-macOS-arm64.zip`. Existing assets are never overwritten.

The [verification workflow](../../.github/workflows/macos-verify.yml) is dispatched separately
on `macos-latest` after successful distribution or manual builds. It uses the original
commit and downloads the same ZIP by run ID. It verifies the signature, checks the
stapled ticket and Gatekeeper for releases, smoke-tests the extracted app, and runs
the CLI and Qt test suite. A queued or failed check does not delay publication or
withdraw an existing release. Check **Actions → macOS verification** separately.
Keep this workflow on the default branch so the release job can dispatch it.
Artifacts are retained for seven days.

## Signing setup

Set these repository secrets in **Settings → Secrets and variables → Actions**.
Review the tagged workflow and packaging scripts before publishing a release.

| Secret | Value |
| --- | --- |
| `MACOS_CERTIFICATE_BASE64` | Base64 of an exported Developer ID Application identity, including its private key |
| `MACOS_CERTIFICATE_PASSWORD` | Password chosen when exporting the encrypted PKCS #12 file |
| `APPLE_TEAM_ID` | Developer Program team ID matching the signing certificate |
| `ASC_KEY_ID` | App Store Connect API key ID |
| `ASC_ISSUER_ID` | Issuer UUID for the App Store Connect team |
| `ASC_PRIVATE_KEY` | Entire multiline private key from the downloaded .p8 file |

The [Account Holder](https://developer.apple.com/help/account/certificates/create-developer-id-certificates/)
creates the certificate. Export the identity from **Keychain Access → My Certificates**.
Keep the private key, export password and Apple credentials out of the repository.
Create a dedicated [App Store Connect Team API Key](https://developer.apple.com/help/app-store-connect/get-started/app-store-connect-api)
for notarization. Team keys apply across the team's apps. Give the key only the
role needed for submission. The API key authenticates the Apple Notary API. The signing
certificate and private key are still required for rcodesign.
Run the following from this repository locally.

```sh
base64 -i /path/to/developer.p12 | gh secret set MACOS_CERTIFICATE_BASE64
gh secret set MACOS_CERTIFICATE_PASSWORD
gh secret set APPLE_TEAM_ID
gh secret set ASC_KEY_ID
gh secret set ASC_ISSUER_ID
gh secret set ASC_PRIVATE_KEY < /path/to/AuthKey.p8
```

The signing job checks the certificate team and uses a temporary private directory
for the signing identity. Only the publish job has write access to release assets. The Developer ID build uses the hardened
runtime and grants the JIT entitlement to the app launcher and bundled Python worker.
The hosted smoke test checks the Qt UI, CLI and oneDNN CPU execution when available.
Test MLX inference separately on Apple Silicon before publishing.
