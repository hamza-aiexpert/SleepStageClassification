# Release checklist: v1.0.0 with a Zenodo DOI

Zenodo archives a GitHub release and reads its metadata from `CITATION.cff`
(there is no `.zenodo.json`, so the CFF file is the single source).

## Before the release

- [ ] Real results are in `results/` (metrics only, no checkpoints) and the
      README tables and `docs/figures/confusion_matrices.png` come from them.
- [ ] `pytest` passes locally and the CI badge is green on `main`.
- [ ] `upgrade-results` is merged into `main`.
- [ ] `CITATION.cff`: `version: 1.0.0`, and `date-released` set to the release
      date.

## Connect Zenodo (once)

1. Sign in at <https://zenodo.org> with GitHub.
2. Open *Account → GitHub* and switch the `SleepStageClassification`
   repository on.

## Publish

1. On GitHub: *Releases → Draft a new release*, tag `v1.0.0` on `main`,
   title `v1.0.0`, short notes on what the release contains.
2. Publish. Zenodo archives it within a few minutes and mints a DOI.

## After the release

- [ ] Add `doi: <the version DOI>` to `CITATION.cff` (optionally also an
      `identifiers` entry for the concept DOI, which always points to the
      latest version).
- [ ] Add the Zenodo DOI badge to the top of the README (Zenodo shows the
      Markdown for it) and add `doi = {...}` to the software BibTeX entry.
- [ ] Commit these on `main`; they will be part of the next release.
