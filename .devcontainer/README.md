# Devcontainer & renv Setup Guide

This document outlines the troubleshooting steps and fixes applied to the `devcontainer.json` and `Dockerfile` to handle R version updates and workspace mounting. Reference this guide when updating R or moving the project to a new host machine.

## 1. Handling R Version & Package Updates (`renv.lock`)
**Modernization:** The devcontainer environment is synchronized to **R 4.6.1**, and `renv.lock` has been snapshotted to record package versions compatible with R 4.6.
* `"RENV_CONFIG_R_VERSION_CHECK": "false"` is retained in `remoteEnv` to avoid blocking on minor R patch updates.
* `"RENV_CONFIG_EXTERNAL_LIBRARIES": "/usr/local/lib/R/site-library"` exposes the global `languageserver` package to VS Code's R extension while keeping `renv.lock` clean.
* `postCreateCommand` executes `renv::restore(prompt = FALSE)` directly.
* Note on R 4.6+ internals: R 4.6 deprecated internal symbols like `R_NamespaceRegistry`, requiring modernized C/C++ packages (e.g. `Rcpp >= 1.1.2`, `S7 >= 1.0.0`, `rlang >= 1.3.0`).

## 2. System Library Dependencies
* **`libuv1-dev` & `cmake`:** Required by the `fs` package for filesystem operations in R/knitr/rmarkdown. These are installed in the `Dockerfile`.
* **Quarto & Pandoc:** Quarto CLI is installed dynamically with a fallback release tag (`ARG QUARTO_DEFAULT_VERSION="1.11.9"`), and its bundled Pandoc is symlinked to `/usr/local/bin/pandoc`.

## 3. Docker Mount Failures
**The Issue:** The container crashes on startup with `mkdir E:\: The system cannot find the path specified` (or `bind source path does not exist` on Linux).
**The Fix Applied:** Removed missing host drives (`C:/`, `E:/`, `F:/`) from the `mounts` array in `devcontainer.json`, and mounted sibling Linux host repositories (`startup_business_development` and `tarfy-website`) under `/workspaces/`.
**Future Prevention:** Only bind-mount local host paths that exist and are accessible on the host machine running Docker (note that Linux paths are case-sensitive and must start with `/`).

## 4. R Language Server `00LOCK` Errors
**The Issue:** The R Language Server fails to start, displaying `ERROR: failed to lock directory .../00LOCK-renv`.
**The Fix Applied:** Deleted the leftover lock folder created by a previously interrupted installation.
**Future Prevention:** If a devcontainer rebuild or `renv` installation gets interrupted abruptly in the future, run the following command in the terminal to clear the lock before restarting the R Language Server:

```bash
rm -rf /workspaces/boredengineer-quarto-website/renv/library/linux-ubuntu-jammy/R-*/x86_64-pc-linux-gnu/00LOCK-*
```

