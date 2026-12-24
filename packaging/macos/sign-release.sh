set -euo pipefail
: "${MACOS_CERTIFICATE_BASE64:?}" "${MACOS_CERTIFICATE_PASSWORD:?}" "${APPLE_TEAM_ID:?}"
umask 077
app="dist/Kukkiri MLX.app"
archive="${1:?signed archive path required}"
temp=$(mktemp -d)
keychain="$temp/signing.keychain-db"
cleanup() {
    security delete-keychain "$keychain" || true
    rm -rf "$temp"
}
trap cleanup EXIT
password=$(openssl rand -hex 32)
security create-keychain -p "$password" "$keychain"
security set-keychain-settings -lut 7200 "$keychain"
security unlock-keychain -p "$password" "$keychain"
security list-keychains -d user -s "$keychain" "$HOME/Library/Keychains/login.keychain-db"
printf '%s' "$MACOS_CERTIFICATE_BASE64" | base64 -D > "$temp/developer.p12"
security import "$temp/developer.p12" -k "$keychain" -P "$MACOS_CERTIFICATE_PASSWORD" -T /usr/bin/codesign
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$password" "$keychain" >/dev/null
identity=$(security find-identity -v -p codesigning "$keychain" | awk -v team="($APPLE_TEAM_ID)" '/Developer ID Application:/ && index($0,team) {print $2}')
[[ "$identity" =~ ^[0-9A-Fa-f]{40}$ ]] || { echo "Expected one matching Developer ID Application identity"; exit 1; }
python3 packaging/macos/sign.py "$identity"
ditto -c -k --keepParent "$app" "$archive"
