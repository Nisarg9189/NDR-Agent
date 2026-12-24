import pytest

from ndr_agent.redact import apart


@pytest.mark.parametrize(
    ("text", "landmark", "hidden"),
    [
        ("Flat 5, Link Road, D-Mart ke saamne", "D-Mart", ["Flat 5, Link Road", "D-Mart"]),
        ("Flat 302, Sector 21, near SBI ATM", "SBI ATM", ["Flat 302, Sector 21", "SBI ATM"]),
        ("सेक्टर 21, एसबीआई एटीएम के पास", "एसबीआई एटीएम", ["सेक्टर 21", "एसबीआई एटीएम"]),
        # More than a word or two, or a number, is address and stays hidden.
        ("Flat 302 Sector 21 near SBI ATM", "SBI ATM", ["Flat 302 Sector 21 near", "SBI ATM"]),
    ],
)
def test_the_landmark_gets_a_placeholder_of_its_own(text, landmark, hidden):
    start = text.index(landmark)

    spans = apart(text, [(0, len(text), "ADDRESS")], (start, start + len(landmark)))

    assert [text[a:b] for a, b, _ in spans] == hidden
    assert [text[a:b] for a, b, kind in spans if kind == "LANDMARK"] == [landmark]


def test_without_a_landmark_nothing_changes():
    assert apart("12, MG Road", [(0, 11, "ADDRESS")], None) == [(0, 11, "ADDRESS")]
