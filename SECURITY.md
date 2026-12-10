# Security and execution boundaries

This is a local, single-user research workbench. Its loopback listener, session
token, Host/Origin validation and CSP are not a multi-user authentication system.
Do not expose the service as an unrestricted remote application.

Treat generated responses and numerical programs as untrusted. Functional Python
execution and generated edit programs belong in the existing Bubblewrap/seccomp
containment path, without network, cloud credentials or model mounts. Do not add
a host-execution fallback when containment is unavailable.

Conversational intake receives the current description and clarification answers.
It produces schema-validated data, not executable setup code. Provider credentials
stay in the configured environment; provider requests are explicit actions.
Fresh context does not guarantee a correct or unbiased proposal.

Do not put credentials, private prompts, raw provider transcripts or restricted
evaluation material into public issues or release bundles. No public vulnerability
reporting channel has been configured yet. Before release, the maintainer must
publish a private contact route for sensitive reports.

Repository exclusions are not a history scrub. The existing development history
must be reviewed separately before any public push. See
[the release boundary](docs/maintainers/releasing.md).
