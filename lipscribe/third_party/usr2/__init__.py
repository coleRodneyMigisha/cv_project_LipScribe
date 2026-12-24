"""USR 2.0 model and beam search, copied from https://github.com/ahaliassos/usr2 at commit
e9e9c94e8d827efbb28e9a4b9d5d2d97a583b129 (MIT licence, see LICENSE; its espnet parts are Apache 2.0).

Changes: imports point at this package; ``distutils``, ``six`` and ``pdb`` imports and the unused
ShuffleNet front-end are removed (``distutils`` no longer exists in Python 3.12 and later).
"""
