"""The messages our code sends itself, in each language, and which language to use.

The model writes the rest, in whatever language the customer writes. These go out without it,
so each is written here once per language.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any

from ndr_agent.redact import CITIES

DEFAULT = "en"

#: For a customer with no language on record: what the TMS gives everyone else in that city. Any
#: other city gets English.
_SPOKEN_IN = {
    "Chennai": "ta",
    "Coimbatore": "ta",
    "Delhi": "hi",
    "Jaipur": "hi",
    "Lucknow": "hi",
    "Mumbai": "hi",
    "Patna": "hi",
}

_FIRST = {
    "en": "Hello, this is Dellivery about your {brand} order. {why}\n\n"
    "What would you like us to do? You can reply in {languages}. "
    "Reply STOP to get no more messages.",
    "hi": "नमस्ते, यह संदेश Dellivery की ओर से आपके {brand} ऑर्डर के बारे में है। {why}\n\n"
    "आप क्या चाहेंगे? आप {languages} में जवाब दे सकते हैं। "
    "संदेश बंद करने के लिए STOP लिखें।",
    "hinglish": "Namaste, yeh message Dellivery ki taraf se aapke {brand} order ke baare mein hai. "
    "{why}\n\n"
    "Aap kya chahenge? Aap {languages} mein reply kar sakte hain. "
    "Messages band karne ke liye STOP likhein.",
    "ta": "வணக்கம், உங்கள் {brand} ஆர்டர் குறித்து Dellivery-யிலிருந்து இந்தச் செய்தி. {why}\n\n"
    "நாங்கள் என்ன செய்ய வேண்டும்? {languages}-இல் "
    "பதிலளிக்கலாம். செய்திகளை நிறுத்த STOP என்று அனுப்புங்கள்.",
}
#: The languages on offer, named and ordered for a reader of each, and the word for "or".
_OFFER = {
    "en": (("en", "hi", "hinglish", "ta"), "or"),
    "hi": (("hi", "en", "hinglish", "ta"), "या"),
    "hinglish": (("hinglish", "en", "hi", "ta"), "ya"),
    "ta": (("ta", "en", "hi", "hinglish"), "அல்லது"),
}
_NAMES = {"en": "English", "hi": "Hindi (हिंदी)", "hinglish": "Hinglish", "ta": "Tamil (தமிழ்)"}
_OWN_NAMES = {"hi": "हिंदी", "ta": "தமிழ்"}
#: Under a first message whose language is a guess, for someone who cannot read it.
_IN_ENGLISH = (
    "\n\nEnglish: your {brand} order could not be delivered. Tell us what you would like us to do, "
    "in any of these languages."
)
_WHY = {
    "en": {
        "CUSTOMER_NOT_REACHABLE": "It was not delivered because our courier could not reach you.",
        "ADDRESS_ISSUE": "It was not delivered because our courier could not find your address.",
        "FUTURE_DELIVERY_REQUESTED": "It was not delivered because you asked for delivery on a "
        "later day.",
        "CUSTOMER_REFUSED": "It was not delivered because the parcel was not accepted.",
        "COD_NOT_READY": "It was not delivered because the cash was not ready at the door.",
        "": "It could not be delivered.",
    },
    "hi": {
        "CUSTOMER_NOT_REACHABLE": "हमारा कूरियर आपसे संपर्क नहीं कर पाया, इसलिए डिलीवरी नहीं हो सकी।",
        "ADDRESS_ISSUE": "हमारे कूरियर को आपका पता नहीं मिला, इसलिए डिलीवरी नहीं हो सकी।",
        "FUTURE_DELIVERY_REQUESTED": "आपने किसी और दिन डिलीवरी के लिए कहा था, इसलिए अभी डिलीवरी नहीं हुई।",
        "CUSTOMER_REFUSED": "पार्सल स्वीकार नहीं किया गया, इसलिए डिलीवरी नहीं हो सकी।",
        "COD_NOT_READY": "नकद पैसे तैयार नहीं थे, इसलिए डिलीवरी नहीं हो सकी।",
        "": "इसकी डिलीवरी नहीं हो सकी।",
    },
    "hinglish": {
        "CUSTOMER_NOT_REACHABLE": "Hamara courier aapse contact nahi kar paya, isliye delivery "
        "nahi ho saki.",
        "ADDRESS_ISSUE": "Hamare courier ko aapka address nahi mila, isliye delivery nahi ho saki.",
        "FUTURE_DELIVERY_REQUESTED": "Aapne kisi aur din delivery ke liye kaha tha, isliye abhi "
        "delivery nahi hui.",
        "CUSTOMER_REFUSED": "Parcel accept nahi kiya gaya, isliye delivery nahi ho saki.",
        "COD_NOT_READY": "Cash ready nahi tha, isliye delivery nahi ho saki.",
        "": "Iski delivery nahi ho saki.",
    },
    "ta": {
        "CUSTOMER_NOT_REACHABLE": "எங்கள் கூரியரால் உங்களைத் தொடர்பு கொள்ள முடியவில்லை, அதனால் டெலிவரி "
        "செய்ய முடியவில்லை.",
        "ADDRESS_ISSUE": "எங்கள் கூரியரால் உங்கள் முகவரியைக் கண்டுபிடிக்க முடியவில்லை, அதனால் டெலிவரி செய்ய "
        "முடியவில்லை.",
        "FUTURE_DELIVERY_REQUESTED": "நீங்கள் வேறொரு நாளில் டெலிவரி கேட்டிருந்தீர்கள், அதனால் இன்னும் டெலிவரி "
        "செய்யவில்லை.",
        "CUSTOMER_REFUSED": "பார்சல் ஏற்றுக்கொள்ளப்படவில்லை, அதனால் டெலிவரி செய்ய முடியவில்லை.",
        "COD_NOT_READY": "ரொக்கப் பணம் தயாராக இல்லை, அதனால் டெலிவரி செய்ய முடியவில்லை.",
        "": "இதை டெலிவரி செய்ய முடியவில்லை.",
    },
}
_NO_BRAND = {"en": "online", "hi": "ऑनलाइन", "hinglish": "online", "ta": "ஆன்லைன்"}

_REMINDER = {
    "en": "Your {brand} parcel is still waiting. Reply with a day that suits you, or STOP to get "
    "no more messages.",
    "hi": "आपका {brand} पार्सल अभी भी डिलीवरी के इंतज़ार में है। जो दिन आपके लिए ठीक हो, वह बताएँ, या "
    "संदेश बंद करने के लिए STOP लिखें।",
    "hinglish": "Aapka {brand} parcel abhi bhi delivery ke intezaar mein hai. Jo din aapke liye "
    "theek ho, woh batayein, ya messages band karne ke liye STOP likhein.",
    "ta": "உங்கள் {brand} பார்சல் இன்னும் டெலிவரிக்காகக் காத்திருக்கிறது. உங்களுக்கு வசதியான நாளைச் "
    "சொல்லுங்கள், அல்லது செய்திகளை நிறுத்த STOP என்று அனுப்புங்கள்.",
}
GOODBYE = {
    "en": "Okay, we will not message you again.",
    "hi": "ठीक है, हम आपको अब और संदेश नहीं भेजेंगे।",
    "hinglish": "Theek hai, hum aapko ab aur message nahi bhejenge.",
    "ta": "சரி, இனி உங்களுக்குச் செய்தி அனுப்ப மாட்டோம்.",
}
TOO_LONG = {
    "en": "A team member will continue this chat with you.",
    "hi": "अब हमारी टीम के एक सदस्य आपसे इस चैट में बात करेंगे।",
    "hinglish": "Ab hamari team ke ek member aapse is chat mein baat karenge.",
    "ta": "எங்கள் குழுவைச் சேர்ந்த ஒருவர் இந்த உரையாடலைத் தொடர்வார்.",
}
UNAVAILABLE = {
    "en": "Sorry, I could not process that just now. Our team will follow up with you.",
    "hi": "माफ़ कीजिए, अभी यह पूरा नहीं हो सका। हमारी टीम आपसे संपर्क करेगी।",
    "hinglish": "Maaf kijiye, abhi yeh poora nahi ho saka. Hamari team aapse contact karegi.",
    "ta": "மன்னிக்கவும், இதை இப்போது முடிக்க முடியவில்லை. எங்கள் குழு உங்களைத் தொடர்பு கொள்ளும்.",
}

_HINGLISH = re.compile(
    r"\b(?:hai|hain|nahi|nahin|haan|aap|aapko|aapka|kal|parso|subah|shaam|dopahar|karo|kar|kiya"
    r"|bhej|bhejo|bhejna|chahiye|wapas|galat|ghar|paas|mera|mujhe|maine|kya|kyu|kyun|abhi|theek"
    r"|mat|toh|lunga|batao|kaun|raha|rahi|sakta|sakte|milega|hum|karna|karni|karke|kijiye|dijiye"
    r"|dena|nhi|tha|thi|hoon|hu|ka|ki|ko|ke|se|mein|kab|kahan|kitne|kaise|wahi|wala|purana|naya|nayi"
    r"|bhai|aayega|aayegi|chahte|bol|unko|usko)\b",
    re.IGNORECASE,
)
_ENGLISH = re.compile(
    r"\b(?:i|i'm|my|me|you|we|it|is|was|the|this|that|to|for|and|not|don't|can|will|please|want"
    r"|yes|no|when|why|what|where|deliver|tomorrow|today|return|cancel|correct|sorry)\b",
    re.IGNORECASE,
)


def written_in(text: str) -> str | None:
    """The language of a customer's message; None if it does not show, as in "ok" or an address."""
    if re.search(r"[\u0b80-\u0bff]", text):
        return "ta"
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    if _HINGLISH.search(text):
        return "hinglish"
    return "en" if len(_ENGLISH.findall(text.replace("’", "'"))) >= 2 else None


def language_of(ndr: Mapping[str, Any]) -> tuple[str, bool]:
    """The language to open in, and whether it is a guess from the city."""
    on_record = str((ndr.get("customer") or {}).get("preferred_language") or "").lower()
    if on_record in _FIRST:
        return on_record, False
    city = str((ndr.get("address") or {}).get("city") or "")
    return _SPOKEN_IN.get(CITIES.get(city.lower(), city), DEFAULT), True


def in_language(texts: Mapping[str, str], language: str) -> str:
    return texts.get(language) or texts[DEFAULT]


def _offer(language: str, languages: Collection[str]) -> str:
    order, either = _OFFER[language]
    names = [
        _OWN_NAMES.get(code, _NAMES[code]) if code == language else _NAMES[code]
        for code in order
        if code in languages
    ]
    return f" {either} ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


def first(
    language: str,
    *,
    brand: str,
    reason_code: str,
    guessed: bool = False,
    languages: Collection[str] = tuple(_NAMES),
) -> str:
    language = language if language in _FIRST else DEFAULT
    why = _WHY[language].get(reason_code) or _WHY[language][""]
    text = _FIRST[language].format(
        brand=brand or _NO_BRAND[language], why=why, languages=_offer(language, languages)
    )
    if guessed and language != DEFAULT and DEFAULT in languages:
        text += _IN_ENGLISH.format(brand=brand or _NO_BRAND[DEFAULT])
    return text


def reminder(language: str, *, brand: str) -> str:
    language = language if language in _REMINDER else DEFAULT
    return _REMINDER[language].format(brand=brand or _NO_BRAND[language])
