* Fixed ``os.waitstatus_to_exitcode()`` and ``msvcrt.open_osfhandle()``
  raising ``TypeError`` on Windows when given a symbolic ``int``. The same
  goes for ``os.get_handle_inheritable()``, ``os.set_handle_inheritable()``
  and ``os.waitpid()`` on Windows with Python 3.14+.
  (`see #467 <https://github.com/pschanely/CrossHair/issues/467>`__)
