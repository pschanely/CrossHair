* Before Python 3.12, codec stream writers and ``io.BytesIO()`` no longer raise
  ``TypeError`` when given symbolic bytes, so codec stream readers and writers
  can be analyzed.
  (`see #694 <https://github.com/pschanely/CrossHair/issues/694>`__)
