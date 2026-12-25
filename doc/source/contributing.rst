************
Contributing
************

Coordinate First
================

Before you create a pull request, consider `creating a new issue`_ first
or checking in on `discord`_ to coordinate.

It might be that we are already working on the same or similar feature, but we
haven't made our work visible yet.

AI assistance is welcome; please make sure your agent has read `AGENTS.md`_.
(it's worth a human read too!)

.. _creating a new issue: https://github.com/pschanely/CrossHair/issues/new/choose
.. _discord: https://discord.gg/rUeTaYTWbb
.. _AGENTS.md: https://github.com/pschanely/CrossHair/blob/main/AGENTS.md

Create a Development Environment
================================

We usually develop in a `virtual environment`_.
To create one, change to the root directory of the repository and invoke:

.. code-block::

    python -m venv venv


You need to activate it. On *nix (Linux, Mac, *etc.*):

.. code-block::

    source venv/bin/activate

and on Windows:

.. code-block::

    venv\Scripts\activate

.. _virtual environment: https://docs.python.org/3/tutorial/venv.html

Install Development Dependencies
================================

Once you activated the virtual environment, you can install the development
dependencies using ``pip``:

.. code-block::

    pip3 install --editable .[dev]

The `--editable <pip-editable_>`_ option is necessary so that all the changes
made to the repository are automatically reflected in the virtual environment
(see also `this StackOverflow question <pip-editable-stackoverflow_>`_).

.. _pip-editable: https://pip.pypa.io/en/stable/reference/pip_install/#install-editable
.. _pip-editable-stackoverflow: https://stackoverflow.com/questions/35064426/when-would-the-e-editable-option-be-useful-with-pip-install

Pre-commit Checks
=================

We provide a battery of pre-commit checks (ruff, mypy, etc.) to make the code
uniform and consistent across the code base.

To run all pre-commit checks, run from the root directory:

.. code-block::

    pre-commit run --all-files

The pre-commit hooks also run as part of our continuous integration pipeline.

Tests
=====

The pre-commit command will run smoke tests, but you can run the full set
of tests with pytest; use a command like this:

.. code-block::

    env PYTHONHASHSEED=0 python -m pytest -n auto --dist worksteal

There are many tests, but they parallelize; having more cores will help a lot.
Note that the super fast tests run first; don't assume pytest is hanging later on!


Log User-Facing Changes
=======================

Describe each user-facing change in a new file under ``doc/changes/``, named
after your branch or issue (for example, ``doc/changes/608.rst``). Write one or
more reStructuredText bullets in the style of the `changelog`_:

.. code-block:: rst

     * Fixed ``reversed()`` on a mutated symbolic dict yielding overwritten
       keys twice.
       (`see #518 <https://github.com/pschanely/CrossHair/issues/518>`__)

The documentation build lists these files under "Next Version". At release
time, ``python -m crosshair.tools.changelog VERSION`` moves them into a new
section of ``doc/source/changelog.rst`` and deletes them.

.. _changelog: https://crosshair.readthedocs.io/en/latest/changelog.html


Write Commit Message
====================

We follow Chris Beams' `guidelines on commit messages`_:

1) Separate subject from body with a blank line
2) Limit the subject line to 50 characters
3) Capitalize the subject line
4) Do not end the subject line with a period
5) Use the imperative mood in the subject line
6) Wrap the body at 72 characters
7) Use the body to explain *what* and *why* vs. *how*

.. _guidelines on commit messages: https://chris.beams.io/posts/git-commit/


Open a Pull Request
===================

To keep things moving quickly, we typically amend PRs directly rather than
issuing PR feedback - check the "Allow edits by maintainers" option when
opening a pull request.

If you aren't already on the contributor list below, feel free to add yourself.


Contributor List
================

In order of initial commit. Many thanks!

* `Phillip Schanely <https://github.com/pschanely>`_
* `Edward Haigh <https://github.com/oneEdoubleD>`_
* `Saul Shanabrook <https://github.com/saulshanabrook/>`_
* `Marko Ristin <https://github.com/mristin>`_
* `Rik de Kort <https://github.com/Rik-de-Kort>`_
* `Dmytro Khomutnyk <https://github.com/XoMute>`_
* `Martin Matějek <https://github.com/mmtj>`_
* `Loïc Montandon <https://github.com/lmontand>`_
* `Alec Delaney <https://github.com/tekktrik>`_
* `Zac Hatfield-Dodds <https://github.com/Zac-HD>`_
* `Tomasz Kosiński <https://github.com/azewiusz>`_
* `Abhiram Bellur <https://github.com/Abhiram98>`_
* `Kevin Turcios <https://github.com/KRRT7>`_
* `Tony Dang <https://github.com/Dang-Hoang-Tung>`_
* `Michael Schvarcz <https://github.com/michael-schvarcz>`_
* `Antonin Peronnet <https://github.com/rambip>`_ (with help from Claude)
* `Rahul Kuchhadia <https://github.com/rahul188>`_
* `Junyi Yao <https://github.com/Kylinny>`_
* `Weike Yang <https://github.com/a9320>`_
