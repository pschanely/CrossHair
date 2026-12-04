****************
IDE Integrations
****************

Consider installing a CrossHair plugin for your IDE:

* `Emacs`_
* `PyCharm`_
* `Thonny`_
* `VS Code`_

.. _Emacs: https://github.com/pschanely/emacs-flycheck-crosshair
.. _PyCharm: https://plugins.jetbrains.com/plugin/16266-crosshair-pycharm
.. _Thonny: https://pypi.org/project/thonny-crosshair/
.. _VS Code: https://marketplace.visualstudio.com/items?itemName=CrossHair.crosshair

Not using one of these? It's likely easy to integrate CrossHair with your IDE.
You can run CrossHair using the Language Server Protocol (preferred), or parse its
command line output - the two options are explained below.
Finally, if you do publish a plugin for your favorite editor,
submit a pull request adding it to the list above!

Integrate using the Language Server Protocol
--------------------------------------------

Most IDEs support the
`Language Server Protocol (LSP) <https://microsoft.github.io/language-server-protocol/>`__,
either natively or through an extension/library.
It's best to run CrossHair via LSP: having a persistent process in the background
gives CrossHair a much better chance of finding counterexamples.
And, to make things simple, an LSP server already available when you install CrossHair.

You'll need to configure a command line so that your IDE can start the LSP server.
Set something like this: ``{PATH-TO-PROJECT-PYTHON}python -m crosshair server``.
After your IDE starts the server,
it will send notifications when files are opened or saved;
the server will continuously check them and send diagnostics (counterexamples) back.
One wrinkle: because CrossHair needs to run in the same Python environment as
the project, it's important to start the LSP server using the same python executable
as the project. You might also want check whether crosshair is installed in the
project's python environment before attempting to start the server.

Add ``--max_uninteresting_iterations`` to the command line to limit how much effort
the server spends checking each condition.

The server also sends a ``crosshair/status`` notification whenever its progress
changes. Clients may ignore it, or use it to show whether CrossHair is busy.
Its parameters look like this:

.. code-block:: json

    {
      "state": "idle",
      "paths": 12,
      "files": [
        {
          "uri": "file:///project/foo.py",
          "running": false,
          "settleReason": "no_open_conditions",
          "budget": 10,
          "analyses": 1,
          "paths": 12,
          "openConditions": 0,
          "concludedConditions": 1,
          "messageCounts": {"POST_FAIL": 1}
        }
      ]
    }

``state`` is ``"analyzing"`` while any file still has work left, and ``"idle"``
once no further analysis will happen until a file changes.
``paths`` counts the execution paths explored since the server started.
Each entry of ``files`` describes an open file since it, or something it imports,
last changed:

* ``running``: whether the file is being analyzed right now.
* ``settleReason``: why analysis of the file has stopped, or ``null`` while it
  continues. One of:

  * ``"no_open_conditions"``: every condition was confirmed or refuted.
  * ``"budget_cap"``: ``budget`` reached ``--max_uninteresting_iterations``.
  * ``"quiet"``: several analyses in a row, each with double the ``budget`` of
    the last, found nothing new. Open conditions may remain.

* ``budget``: the ``max_uninteresting_iterations`` for checking each open
  condition in the file's next analysis.
* ``analyses`` and ``paths``: how many analyses ran, and the paths they explored.
* ``openConditions``: conditions that are neither confirmed nor refuted
  (``null`` before the first analysis finishes).
* ``concludedConditions``: conditions that are confirmed or refuted, and so are
  no longer analyzed.
* ``messageCounts``: the file's current results, counted by kind.

Integrate by parsing command output
-----------------------------------

An alternative to using the Language Server Protocol is to have your IDE run a command
whenever a file is saved, and parse the results.
The ``crosshair check [FILENAME]`` command will yield results in the same format
as the mypy type checker.
Namely, it exits with a non-zero code for errors, and produces lines formatted as
``{FILENAME}:{LINE_NUMBER}: error: {MESSAGE}``.
You might even be able to copy an existing mypy plugin for your IDE.
