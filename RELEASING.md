# Releasing a new version

PyPI uploads are automatic: publishing a GitHub release runs `.github/workflows/publish.yml`, which
tests, builds and uploads to PyPI through Trusted Publishing (no API token). Zenodo archives the same
release and gives it a DOI.

1. Bump `version` in `pyproject.toml` and `__version__` in `src/agrnu/__init__.py`, and add the
   version to `CHANGELOG.md` and `CITATION.cff` (`version` and `date-released`).
2. Push to `main` and wait for the **tests** workflow to pass.
3. On GitHub: **Releases → Draft a new release**. Tag `vX.Y.Z` (the same version, with a `v`),
   target `main`, title `agrnu X.Y.Z`, the changelog entry as notes. **Publish release**.
4. Watch the **publish** workflow on the Actions tab. It stops before uploading if the tag and the
   version in `pyproject.toml` differ.
5. Check https://pypi.org/project/agrnu/, and the new version under the Zenodo all-versions DOI
   (https://doi.org/10.5281/zenodo.25840190).

## One-time setup (done once)

On PyPI, project `agrnu` → **Manage** → **Publishing** → add a GitHub publisher:
owner `Sandipan16091988`, repository `agrnu`, workflow `publish.yml`, environment `pypi`.

To check the setup at any time without releasing anything: Actions tab → **publish** → **Run
workflow**. It builds and tests, then asks PyPI for an upload token the way a release would and
throws it away unused. The job "Check that PyPI trusts this workflow" passes if the setup is right.
