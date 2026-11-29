"""Public normalisers (stable API): `from tributary import normalise`.

>>> normalise.org_name("ACME IT SOLUTIONS LIMITED t/a Acme")
OrgName(registered='acme it solutions', trading='acme')
"""

from tributary.resolve.normalisers import (
    OrgName,
    address,
    date,
    email,
    extract_postcode,
    fold,
    org_name,
    person_name,
    person_name_tokens,
    phone,
    postcode,
    soundex,
    text,
)

__all__ = [
    "OrgName",
    "address",
    "date",
    "email",
    "extract_postcode",
    "fold",
    "org_name",
    "person_name",
    "person_name_tokens",
    "phone",
    "postcode",
    "soundex",
    "text",
]
