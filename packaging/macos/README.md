# macOS releases

The [release workflow](../../.github/workflows/macos-release.yml) assembles the
Apple Silicon app on Ubuntu, stages macOS ARM64 CPython and wheels with uv, and
relocates FFmpeg Homebrew bottles. A separate Linux job signs the runtime before
recording its digest in the launcher.

## Publish from a local Swift build

To keep the release independent of macOS runner availability, compile the launcher
on a Mac from the clean release commit. Push that commit first. Prepare release
notes in a file outside the checkout and adjust the tag and branch below.

```sh
repo=iXerol/kukkiri-mlx
tag=v0.3.0-alpha.3
branch=release/0.3.0
build=$(mktemp -d)
swift build --package-path packaging/macos --scratch-path "$build" -c release --arch arm64
launcher="$build/release/Kukkiri"
gh release create "$tag" "$launcher" -R "$repo" --target "$(git rev-parse HEAD)" \
  --draft --prerelease --title "Kukkiri MLX $tag" --notes-file /tmp/release-notes.md
gh workflow run macos-release.yml -R "$repo" --ref "$branch" \
  -f draft_tag="$tag" -f launcher_sha256="$(shasum -a 256 "$launcher" | cut -d' ' -f1)"
```

Ubuntu checks the draft target and launcher digest. After uploading both notarized
archives, it removes the temporary launcher from the draft and publishes the release.
Keep the draft private until the workflow finishes.

For a release published directly on GitHub or a manual run without draft inputs,
a macOS runner compiles only the launcher. Run **Actions → macOS release → Run workflow** to exercise the pipeline without
Apple credentials. Download the `macOS-arm64` artifact and extract the ad hoc ZIP
with Archive Utility or `ditto -x -k`. Keep the app and runtime ZIP together.

Publishing a GitHub Release on this fork signs both components with Developer ID,
submits both archives to Apple in parallel and staples the accepted ticket to the app.
After both submissions succeed, the publish job attaches
`Kukkiri-MLX-macOS-arm64-<version>.zip` and `Kukkiri-Runtime-macOS-arm64-<version>.zip`.
Existing release assets are never overwritten.

## Post-release verification

The release workflow dispatches [macOS verification](../../.github/workflows/macos-verify.yml)
on the release tag or manual build ref. Keep the workflow registered on the default
branch. Verification checks out the originating commit and downloads the distribution
ZIPs by run ID. Artifacts are retained for seven days.
The macOS runner verifies signatures, checks Gatekeeper and the stapled ticket for releases,
and smoke-tests the extracted app before running CLI, Qt and Swift tests.
A queued or failed verification does not block publication or withdraw an existing release.
Check **Actions → macOS verification** separately and rerun failed checks there.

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
for the signing identity. The launcher and publish jobs need write access to read and update drafts. The verification dispatch job can start Actions runs. The Developer ID build uses the hardened
runtime and grants the JIT entitlement to the app launcher and bundled Python worker.
The hosted smoke test checks the SwiftUI app and bundled worker, CLI and oneDNN CPU execution when available.

Run the Swift tests from the repository root with `swift test --package-path packaging/macos`.
The optional restore test uses the packaged worker, Python and FFmpeg. Set
`KUKKIRI_DIST` to the directory containing the app and runtime ZIP (default `dist`)
and point `KUKKIRI_TEST_RESTORE_WEIGHTS` at local kiyo-v4 and detector weights.
The test restores one second of the mosaicked strawberry demo and checks that the
worker reports 24 restored frames and that all 24 frames decode.

```sh
KUKKIRI_TEST_RESTORE_WEIGHTS=/path/to/weights swift test --package-path packaging/macos --filter RestoreTests
```

Test MLX inference separately on Apple Silicon before publishing.
