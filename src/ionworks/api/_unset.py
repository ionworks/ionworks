"""Distinguish omitted PATCH fields from explicit JSON null."""

from enum import Enum


class Unset(Enum):
    TOKEN = "_unset"


UNSET = Unset.TOKEN
