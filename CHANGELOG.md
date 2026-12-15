# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased](https://github.com/felixhekhorn/geko/compare/v0.1.3...HEAD)

## [0.1.3](https://github.com/felixhekhorn/geko/compare/v0.1.2...v0.1.3) - 2026-12-15

### Fixed

- Fix typo in `singlet_iterate`. Thank you Valerio Bertone.
- Fix bug in operator composition. Thank you Valerio Bertone.
- Regularize operator at x = 1. Thank you Valerio Bertone.

## [0.1.2](https://github.com/felixhekhorn/geko/compare/v0.1.1...v0.1.2) - 2026-11-16

### Fixed

- No evolution, i.e. evolving from `as0` to `as0`, now correctly yields 0, instead of throwing an error

## [0.1.1](https://github.com/felixhekhorn/geko/compare/v0.1.0...v0.1.1) - 2025-07-17

### Added

- Add `apply_pdf_paths` function (similar to eko's `apply_pdf`, but working still on paths)
- Add basic documentation and support for readthedocs.io

## [0.1.0](https://github.com/felixhekhorn/geko/compare/0f60277dd7703aef74f69678765f12fe4d433d48...v0.1.0) - 2025-07-15

- Initial import of basic version from https://gitlab.jyu.fi/ilmahele/photonpdfs
- Basic functionality at LO and NLO accuracy using iterate-exact solution
- Output is a folder
- PyPI deployment
