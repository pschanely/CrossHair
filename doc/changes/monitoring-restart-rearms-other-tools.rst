* Fixed CrossHair failing to intercept some calls on Python 3.12 and 3.13 after
  another ``sys.monitoring`` tool, such as Hypothesis's explain phase (6.176.0
  and later), had disabled line events. Entering the tracer no longer re-arms
  other tools' disabled events.
