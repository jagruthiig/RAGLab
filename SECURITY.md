# Security policy

## Supported versions

Security fixes are applied to the latest version on the default branch. This project is an actively developed engineering platform and does not currently publish a formal long-term-support release line.

## Reporting a vulnerability

Please do not publish credentials, exploit details, or sensitive user data in a public issue. Use GitHub's Private vulnerability reporting feature from the repository Security tab when it is enabled. If that feature is unavailable, contact the repository maintainer privately through GitHub before disclosing the issue publicly.

Include the affected version or commit, impact, reproduction steps, and any suggested mitigation. Do not include real API keys or private documents.

## Deployment security notes

- Set RAGLAB_REQUIRE_API_KEY=true and a high-entropy RAGLAB_API_KEY before exposing the API. The health and readiness probes remain unauthenticated.
- Keep OPENAI_API_KEY separate from RAGLAB_API_KEY.
- Terminate TLS at a trusted reverse proxy; do not expose the application ports directly to the public internet.
- Restrict dashboard access as well as API access. The shared API key is not user identity, per-user authorization, or a replacement for an identity provider.
- Uploaded files, traces, and experiment records can contain sensitive data. Restrict volume access and define retention and backup policies.
- Do not put secrets in source control, Docker build arguments, logs, or issue reports.
