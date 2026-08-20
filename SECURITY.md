# Security Policy

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Contact the repository owner privately through the security contact on their GitHub profile and include the affected component, reproduction steps, expected impact, and suggested mitigation.

Do not include real credentials, personal data, or production records.

## Deployment guidance

- Keep `.env`, API keys, databases, traces, and generated artifacts out of Git.
- Leave `POS_WRITES_ENABLED=false` unless the session is authorized to mutate data.
- Add identity-based authorization before exposing write-capable services to multiple users.
- Keep `AGENT_ALLOWED_SERVICE_HOSTS` narrow and prefer TLS for remote endpoints.
- Bind development services to loopback unless remote access is intentional and protected.
- Review telemetry retention before enabling hosted observability.
- Rotate any credential that is accidentally committed; deleting it from the latest commit is insufficient.

## Supported versions

Security fixes target the current `main` branch. There are no maintained release branches yet.
