"""Stub."""


class Phrased:
    def __init__(self, provider):
        self.provider = provider

    def __getattr__(self, name):
        return getattr(self.provider, name)


def phrase_lines(line, attempt):
    raise NotImplementedError
