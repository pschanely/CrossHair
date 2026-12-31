* ``isinstance()`` on ordinary objects now honors custom instance checks, like
  those of ``Mock(spec=...)``, runtime protocols with data members, and
  metaclasses that define ``__instancecheck__``.
  (`see #759 <https://github.com/pschanely/CrossHair/issues/759>`__)
