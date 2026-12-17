# Environment variables

SurtGIS reads the following environment variables at runtime. Most
configuration is via CLI flags; env vars are for settings that are
awkward to thread through every command.

## `SURTGIS_RAM_BUDGET_GB`

**Consumed by:** `stac composite`

**Default:** `16`

Sets the target peak-RAM budget for the STAC composite pipeline. The
command auto-sizes its `strip_rows` to fit within this budget, accounting
for output buffers, per-scene mask cache, active-band scene strips, band
working set, and decode overhead.

```bash
SURTGIS_RAM_BUDGET_GB=8 surtgis stac composite ...   # conservative
SURTGIS_RAM_BUDGET_GB=24 surtgis stac composite ...  # permissive
```

Real peak is typically within ±30% of the target. See
[Tune the RAM budget](../how-to/ram-budget.md) for sizing guidance.

## `SURTGIS_SERVE_TOKEN`

**Consumed by:** `serve`

**Default:** unset (no token)

When set and not empty, the tile server requires it on every route
except `/healthz` and `/` (the demo page), as
`Authorization: Bearer <token>` or as a `?token=<token>` query parameter
(handy in a MapLibre tile URL; `/tilejson` carries it into the tile
template). It is read from the environment, not from a flag, so it does
not show in `ps` or in the provenance of files the CLI writes.

```bash
SURTGIS_SERVE_TOKEN="$(openssl rand -hex 24)" \
  surtgis serve --bind 0.0.0.0:8080 --root /data --cors-origin https://viewer.example
```

With a token and no `--cors-origin`, any origin may call the server
from a browser (as up to 1.11.0): a page that does not know the token
gets only 401s. Without a token, browsers on other origins are refused
unless `--cors-origin` names them.

A server bound to a non-loopback address without a token prints a
warning: anyone who can reach the port can read sources and submit jobs.

## `XDG_CACHE_HOME`

**Consumed by:** `stac`, `cog` (when `--cache` is enabled)

**Default:** `$HOME/.cache` (Linux), `$HOME/Library/Caches` (macOS)

COG tile cache is stored under `$XDG_CACHE_HOME/surtgis/cog/`. Override
to put the cache on a different disk:

```bash
export XDG_CACHE_HOME=/mnt/fast-ssd/cache
```

## `HOME`

Used as a fallback for `XDG_CACHE_HOME` when the latter is unset. Also
consulted for conventional per-user config paths.

## `CARGO_TERM_COLOR`, `NO_COLOR`, `TERM`

Standard CLI-colour env vars. SurtGIS honours `NO_COLOR=1` to disable
ANSI escapes; useful for CI logs.

## `RUST_LOG`

Controls the `tracing` subscriber's verbosity when you pass `--verbose`.

```bash
RUST_LOG=debug surtgis --verbose terrain slope dem.tif slope.tif
RUST_LOG=surtgis_cloud=trace surtgis --verbose stac composite ...
```

Module-scoped levels (`surtgis_cloud=trace`) are useful for debugging
cloud read issues without drowning in unrelated debug output.

## Variables SurtGIS does **not** consume

Common ones we explicitly don't use:

- `GDAL_DATA`, `PROJ_LIB` — SurtGIS's reprojection uses `proj4rs` which
  embeds its own grid data, not the system GDAL/PROJ installation.
- `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` — not used for
  cop-dem-glo-30 via `s3://` (the bucket is public). For private S3
  buckets, authenticated access is not yet supported.
- `PC_SDK_SUBSCRIPTION_KEY` — Planetary Computer's private-API key. Not
  consumed; SurtGIS uses the public anonymous endpoint.
