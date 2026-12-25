"""Sources of hands. Each has: kind, name (Vietnamese, for the operator), poll(now) -> Observation | None, close().

poll never waits. None means "no new answer yet", which is something else than an answer without a hand in it.
"""
