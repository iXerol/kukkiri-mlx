# macOS releases

Run **Actions → macOS release → Run workflow** for an ad hoc test ZIP. This
uses no Apple credentials. The single macOS job runs the CLI, native queue and legacy Qt checks,
builds and smoke-tests the app, then uploads the ZIP as a workflow artifact.
Download the artifact and extract it with Archive Utility or `ditto -x -k`
to preserve the bundle.

Publishing a GitHub Release on this fork builds the app, runs the same checks,
signs it, submits it through the Apple Notary API, staples the accepted ticket,
checks Gatekeeper, verifies the signature, smoke-tests the packaged app and
attaches `Kukkiri-MLX-macOS-arm64-<version>.zip` and the separately signed and notarized
`Kukkiri-Runtime-macOS-arm64-<version>.zip` to the release. These steps run in order
on one macOS runner. The upload will not overwrite an existing asset.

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

The workflow uses a temporary keychain on a fresh hosted runner and the built-in
GitHub token to attach the release asset. The Developer ID build uses the hardened
runtime and grants the JIT entitlement to the app launcher and bundled Python worker.
The hosted smoke test checks the SwiftUI app and bundled worker, CLI and oneDNN CPU execution when available.
Test MLX inference separately on Apple Silicon before publishing.
