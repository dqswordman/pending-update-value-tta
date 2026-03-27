# External Layout

This folder is the canonical home for third-party code and incoming baseline assets.

## Canonical directories

- `tent/`:
  - official Tent zip extraction
- `EATA/`:
  - official EATA zip extraction
- `DeYO/`:
  - official DeYO zip extraction
- `COME/`:
  - official COME zip extraction
- `test-time-adaptation-benchmark/`:
  - copied benchmark/reference repo from the previous run
- `group_DRO/`:
  - placeholder location for the future spurious-correlation benchmark repo

## Supporting directories

- `archives/`:
  - preserved zip archives for the official baseline repos
- `_previous_refs/`:
  - copied legacy references from the earlier run

## Note on `external_refs/`

The root-level `external_refs/` directory is left in place only as a legacy source because of local filesystem permissions on the old `.git` directories. Future work should treat `external/` as canonical and ignore `external_refs/`.
