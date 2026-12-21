# Security assessment · update path

Scope is limited to the Android update mechanism, test dependencies, publication boundaries and a source review of existing local server settings. This is not a penetration test or a security certification.

## Changes and checks

- `scripts/update_android.ps1` verifies the sideload certificate digest, package ID and workspace version. It compares the native library in the APK and SDK with the local JNI binary. The local artifact checks passed.
- Device mode requires an explicit target and compares the installed APK digest. A matching installation is left in place. Android enforces signature and downgrade policy during replacement. The script does not clear data or uninstall the app.
- Build with the existing signing key. Keep keys, raw logs, prompts containing private data and model files out of source control. A matching digest cannot prove that a build came from a particular commit. Build from the reviewed tree before verification.
- The desktop JSON test dependency is pinned by SHA-256 in CI and excluded from the Android package. CI uses read-only repository permissions for the checks workflow.

## Open checks before wider deployment

Keep inference on loopback by default. Review the CLI and Android origin policies, remote access configuration and authentication together. Add positive and negative tests for exact origins, request limits, invalid credentials and cancellation before recommending a shared network endpoint. Review untrusted model lengths, storage boundaries, JNI failures and log redaction with malformed-input tests. No keys were rotated or new remote services enabled by this update.
