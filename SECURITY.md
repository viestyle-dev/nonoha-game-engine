# Security Policy

## Reporting a Vulnerability

Please use GitHub's **Private Vulnerability Reporting**
(Security tab → "Report a vulnerability") on this repository.
Do not open public issues for security reports.

## Scope

nonoha-game-engine runs an ECS world inside the nonoha engine and delivers its
public state to browser pages. The `World` node reads and writes scene,
prefab and resource files (JSON) inside its graph's data folder; paths that
leave that folder are refused. Edit requests that reach a graph's `edit`
input can create, change and delete entities and write those files, so give
write access only to ends you trust (access levels and tokens are the host
engine's). The browser modules under `nonoha_game_engine/static/` are served
by the engine and load no code from outside addresses. The plugin does not
execute code from files or graph definitions.

The host runtime it plugs into (the nonoha engine) may include script
nodes with their own threat model — see the security policy of the host
project for loading untrusted graphs.

## Supported versions

Security fixes target the latest minor release.
