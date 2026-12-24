"""What the patterns hide, and what they have to leave for the delivery to be fixed."""

from __future__ import annotations

import pytest

from ndr_agent.harness.privacy import mask_text


@pytest.mark.parametrize(
    ("private", "label"),
    [
        ("9876543210", "[phone"),
        ("+91 98765 43210", "[phone"),
        ("(+91) 98765-43210", "[phone"),
        ("098765 43210", "[phone"),
        ("98765.43210", "[phone"),
        ("987 654 3210", "[phone"),
        ("9 8 7 6 5 4 3 2 1 0", "[phone"),
        ("९८७६५४३२१०", "[phone"),
        ("nine eight seven six five four three two one zero", "[number"),
        ("nau aath saat chhe paanch char teen do ek shunya", "[number"),
        ("नौ आठ सात छह पांच चार तीन दो एक शून्य", "[number"),
        ("ஒன்பது எட்டு ஏழு ஆறு ஐந்து நான்கு மூன்று இரண்டு ஒன்று பூஜ்யம்", "[number"),
        ("double nine 8 seven 6 five 4 three 2", "[number"),
        ("kavya.sharma@example.com", "[email"),
        ("kavya sharma99 @ gmail . com".split(" ", 1)[1], "[email"),
        ("kavya.sharma (at) gmail (dot) com", "[email"),
        ("kavya99 at gmail dot com", "[email"),
        ("kavya@okhdfcbank", "[UPI"),
        ("9876543210@ybl", "[UPI"),
        ("4111 1111 1111 1111", "[card"),
        ("4111-1111-1111-1111", "[card"),
        ("4111111111111111", "[card"),
        ("3782 822463 10005", "[card"),
        ("4111 1111 1111 1112", None),  # mistyped: hidden all the same
        ("2345 6789 0123", "[ID"),
        ("2345-6789-0123", "[ID"),
        ("234567890123", "[ID"),
        ("ABCDE1234F", "[ID"),
        ("abcde 1234 f", "[ID"),
        ("50100234567891", "[number"),
    ],
)
def test_private_things_are_hidden_in_every_form(private: str, label: str | None) -> None:
    said = mask_text(f"mera {private}, theek hai")
    assert private not in said and said.startswith("mera [") and said.endswith(", theek hai"), said
    assert label is None or label in said


@pytest.mark.parametrize(
    "said",
    ["OTP 482913", "otp is 4829", "OTP: 48 29 13", "CVV 123", "upi pin 4821", "ओटीपी 482913 है"],
)
def test_a_code_is_hidden_and_its_name_is_not(said: str) -> None:
    hidden = mask_text(said)
    assert "[code hidden]" in hidden and not any(c.isdigit() for c in hidden)
    assert mask_text("4829 is my OTP") == "[code hidden] is my OTP"


@pytest.mark.parametrize(
    "text",
    [
        "Flat 302, Shanti Apartments, Sector 21, near SBI ATM, pincode 560038",
        "House 14, 2nd Cross, pin 411021",
        "pin 411038",
        "411038 nahi, 110016 hai",
        "Flat 302 Sector 21 411038",
        "four one one zero three eight",
        "ek do din baad",
        "kal subah 10 baje, ya 25 December",
        "DLVB51E100002",
        "next attempt 2026-12-25 morning",
        "2026-12-24 10:57:03",
        "c-46b01684fd6b42beb6085d398348507d",
        "Rs 1,299 COD, order 2 items",
        "meet me at home",
        "Sorry, 411021 hai",
        "B-17, Green Park Extension",
        "expected at 5",
    ],
)
def test_what_the_delivery_needs_stays(text: str) -> None:
    assert mask_text(text) == text
