"""Revision-stage tooling added for the Analysis.pdf revision.

This package is deliberately separate from :mod:`ma_isrl`. The frozen protected
campaign binds its implementation identity to the SHA-256 of every file matched
by ``src/ma_isrl/*.py``, so adding a module there would invalidate the recorded
implementation hash of a completed, immutable campaign.
"""
