* Fixed ``os.waitstatus_to_exitcode()`` and ``msvcrt.open_osfhandle()``
  raising ``TypeError`` on Windows when given a symbolic ``int``. The same
  goes for ``os.get_handle_inheritable()``, ``os.set_handle_inheritable()``
  and ``os.waitpid()`` on Windows with Python 3.14+.
  (`see #467 <https://github.com/pschanely/CrossHair/issues/467>`__)
* Fixed CrossHair running ``winreg.DeleteTree()`` (new in Python 3.15) and
  ``winreg.LoadKey()`` for real during analysis. Like the other ``winreg``
  functions that change the registry, they are now blocked side effects.
