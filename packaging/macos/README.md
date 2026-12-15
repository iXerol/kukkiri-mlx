# macOS releases

Run **Actions → macOS release → Run workflow** for an ad hoc test ZIP. This
uses no Apple credentials. Download the artifact and extract its inner ZIP
with Archive Utility or `ditto -x -k` to preserve the bundle.

Publishing a GitHub Release on this fork with a tag such as `v0.1.0` builds
the app on Apple Silicon and runs the portable CLI and Qt tests on Linux.
After those jobs pass, a dedicated macOS job signs the app. A Linux job
submits the signed ZIP through the Apple Notary API and waits for acceptance.
A separate macOS test job staples the ticket, checks Gatekeeper, verifies
the signature and runs the packaged app's smoke test. A Linux job then
attaches the tested `Kukkiri-MLX-macOS-arm64.zip` to the release.
The upload will not overwrite an existing asset.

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
certificate and private key are still required for codesign.
Run the following from this repository locally.

```sh
base64 -i /path/to/developer.p12 | gh secret set MACOS_CERTIFICATE_BASE64
gh secret set MACOS_CERTIFICATE_PASSWORD
gh secret set APPLE_TEAM_ID
gh secret set ASC_KEY_ID
gh secret set ASC_ISSUER_ID
gh secret set ASC_PRIVATE_KEY < /path/to/AuthKey.p8
```

The signing job uses a temporary keychain on a fresh hosted runner. The
workflow uses the built-in GitHub token with `contents: write` only in the
publish job. The app uses the hardened runtime with no entitlement exceptions.
The hosted smoke test checks the Qt UI and CLI without requiring a Metal GPU.
Test MLX inference separately on Apple Silicon before publishing.
