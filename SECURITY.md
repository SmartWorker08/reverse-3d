# Security policy

The current development branch is the maintenance target. No older releases have a separate support commitment.

## Report privately

Use the repository's [Report a vulnerability](https://github.com/SmartWorker08/reverse-3d/security/advisories/new) option if enabled. If unavailable, open a public issue requesting a private contact **without disclosing the problem**. See [GitHub's private reporting guide](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability).

In private, include the affected commit, OS, Python and application versions, the affected script or MCP tool, expected and observed behavior, impact and a minimal synthetic example. Remove personal data and credentials. Do not send private assets or test against other users' systems.

## Local trust boundaries

- The MCP server runs with your account's permissions. Review actions that write files, download assets or start other programs.
- The optional Blender daemon executes Python supplied by local clients. Use it only in a trusted, isolated environment. Do not expose or forward its port. Stop it with `python scripts/blender_daemon.py stop` when finished.
- Inspect scripts and scene files before running them. Use a disposable workspace for third-party inputs. Generated WebGL viewers load JavaScript from a CDN.
- Review reports, EXIF data, source URLs, handoffs and persistent lesson records before sharing. SHA-256 values identify file contents; they are not signatures or proof of reviewer identity.
