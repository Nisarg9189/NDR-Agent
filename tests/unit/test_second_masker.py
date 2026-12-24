import pytest

from ndr_agent.second_masker import SecondMasker


def test_only_what_the_first_finder_left_is_added():
    text = "Rose Villa, Baner Road, kal"
    masker = SecondMasker.__new__(SecondMasker)
    masker._first = lambda _: [(0, 10, "ADDRESS")]
    masker._addresses = lambda _: [(0, 22)]
    assert masker._find(text) == [(0, 10, "ADDRESS"), (12, 22, "ADDRESS")]
    assert text[12:22] == "Baner Road"


@pytest.mark.parametrize("text", ["Flat 12, Baner Road, Pune 411045", "फ्लैट 12, बानेर रोड, पुणे"])
def test_the_city_stays_readable(text):
    street = text.rindex(",")
    masker = SecondMasker.__new__(SecondMasker)
    masker._first = lambda _: [(0, street, "ADDRESS")]
    masker._addresses = lambda _: [(0, len(text.removesuffix(" 411045")))]
    assert masker._find(text) == [(0, street, "ADDRESS")]
