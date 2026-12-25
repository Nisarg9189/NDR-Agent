"""The messages our code sends itself, in each language, and which language to use.

The model writes the rest, in the same language. These go out without it,
so each is written here once per language.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any

DEFAULT = "en"
#: Stands for the failed delivery, so the history the model reads starts with a user turn.
OPENING = "(The courier reported a failed delivery. Open the conversation.)"

_FIRST = {
    "en": "Hello, this is Dellivery about your {brand} order. {why}\n\n"
    "What would you like us to do?{options}{switch}"
    "Reply STOP to get no more messages.",
    "hi": "नमस्ते, यह संदेश Dellivery की ओर से आपके {brand} ऑर्डर के बारे में है। {why}\n\n"
    "आप क्या चाहेंगे?{options}{switch}"
    "संदेश बंद करने के लिए STOP लिखें।",
    "hinglish": "Namaste, yeh message Dellivery ki taraf se aapke {brand} order ke baare mein hai. "
    "{why}\n\n"
    "Aap kya chahenge?{options}{switch}"
    "Messages band karne ke liye STOP likhein.",
    "ta": "வணக்கம், உங்கள் {brand} ஆர்டர் குறித்து Dellivery-யிலிருந்து இந்தச் செய்தி. {why}\n\n"
    "நாங்கள் என்ன செய்ய வேண்டும்?{options}{switch}"
    "செய்திகளை நிறுத்த STOP என்று அனுப்புங்கள்.",
}
#: We stay in the customer's language on record, so this says how to get another.
_SWITCH = {
    "en": "For another language, reply {languages}. ",
    "hi": "दूसरी भाषा के लिए {languages} लिखें। ",
    "hinglish": "Doosri bhasha ke liye {languages} likhein. ",
    "ta": "வேறு மொழிக்கு {languages} என்று அனுப்புங்கள். ",
}
_OR = {"en": "or", "hi": "या", "hinglish": "ya", "ta": "அல்லது"}
_NAMES = {"en": "English", "hi": "Hindi (हिंदी)", "hinglish": "Hinglish", "ta": "Tamil (தமிழ்)"}
_NAMED = re.compile(
    r"english|inglish|angre[jz]i|hindi|hinglish|tamil|अंग्रे|इंग्लिश|हिंदी|हिन्दी|हिंग्लिश|तमिल"
    r"|ஆங்கில|இங்கிலீஷ்|இந்தி|ஹிந்தி|தமிழ்|தமிழில்",
    re.IGNORECASE,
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
#: Said in place of the reason when the courier's remark tells the customer more. Only remarks
#: written out here are used: a new one may hold anything, so it falls back to the reason.
_REMARKED = {
    "en": {
        "phone switched off, no answer at door": "It was not delivered because your phone was "
        "switched off and nobody answered the door.",
        "address incomplete, house number missing": "It was not delivered because the house number "
        "is missing from your address.",
        "could not locate, landmark needed": "It was not delivered because our courier could not "
        "find your address and needs a landmark near it.",
        "pincode mismatch": "It was not delivered because the pincode does not match your address.",
        "customer says not ordered": "It was not delivered because our courier was told that you "
        "did not order it.",
    },
    "hi": {
        "phone switched off, no answer at door": "आपका फ़ोन बंद था और दरवाज़े पर किसी ने जवाब नहीं दिया, "
        "इसलिए डिलीवरी नहीं हो सकी।",
        "address incomplete, house number missing": "आपके पते में मकान नंबर नहीं है, इसलिए डिलीवरी नहीं "
        "हो सकी।",
        "could not locate, landmark needed": "हमारे कूरियर को आपका पता नहीं मिला और पास का कोई लैंडमार्क "
        "चाहिए, इसलिए डिलीवरी नहीं हो सकी।",
        "pincode mismatch": "पिनकोड आपके पते से मेल नहीं खाता, इसलिए डिलीवरी नहीं हो सकी।",
        "customer says not ordered": "हमारे कूरियर को बताया गया कि यह ऑर्डर आपने नहीं किया, इसलिए डिलीवरी "
        "नहीं हो सकी।",
    },
    "hinglish": {
        "phone switched off, no answer at door": "Aapka phone switched off tha aur door par kisi "
        "ne answer nahi kiya, isliye delivery nahi ho saki.",
        "address incomplete, house number missing": "Aapke address mein house number nahi hai, "
        "isliye delivery nahi ho saki.",
        "could not locate, landmark needed": "Hamare courier ko aapka address nahi mila aur paas "
        "ka koi landmark chahiye, isliye delivery nahi ho saki.",
        "pincode mismatch": "Pincode aapke address se match nahi karta, isliye delivery nahi ho "
        "saki.",
        "customer says not ordered": "Hamare courier ko bataya gaya ki yeh order aapne nahi kiya, "
        "isliye delivery nahi ho saki.",
    },
    "ta": {
        "phone switched off, no answer at door": "உங்கள் ஃபோன் ஸ்விட்ச் ஆஃப் ஆகியிருந்தது, வீட்டிலும் யாரும் "
        "பதிலளிக்கவில்லை, அதனால் டெலிவரி செய்ய முடியவில்லை.",
        "address incomplete, house number missing": "உங்கள் முகவரியில் வீட்டு எண் இல்லை, அதனால் டெலிவரி "
        "செய்ய முடியவில்லை.",
        "could not locate, landmark needed": "எங்கள் கூரியரால் உங்கள் முகவரியைக் கண்டுபிடிக்க முடியவில்லை, "
        "அருகிலுள்ள ஒரு அடையாள இடம் (landmark) தேவை, அதனால் டெலிவரி செய்ய முடியவில்லை.",
        "pincode mismatch": "பின்கோடு உங்கள் முகவரியுடன் பொருந்தவில்லை, அதனால் டெலிவரி செய்ய முடியவில்லை.",
        "customer says not ordered": "இந்த ஆர்டரை நீங்கள் செய்யவில்லை என்று எங்கள் கூரியரிடம் சொல்லப்பட்டது, "
        "அதனால் டெலிவரி செய்ய முடியவில்லை.",
    },
}
#: What to offer for each problem, the likeliest first. A return is offered only to someone who
#: refused the parcel: anyone else may still ask for one, but we do not suggest it.
_OFFERS = {
    "CUSTOMER_NOT_REACHABLE": ("reschedule", "address", "prepaid"),
    "ADDRESS_ISSUE": ("address", "landmark", "reschedule"),
    "FUTURE_DELIVERY_REQUESTED": ("reschedule", "address", "prepaid"),
    "CUSTOMER_REFUSED": ("reschedule", "return"),
    "COD_NOT_READY": ("prepaid", "reschedule"),
    "": ("reschedule", "address", "prepaid"),
}
#: The same for a courier's remark that says exactly what is wrong. A landmark does not replace a
#: missing house number or a wrong pincode.
_REMARK_OFFERS = {
    "address incomplete, house number missing": ("address", "reschedule"),
    "pincode mismatch": ("address", "reschedule"),
    "could not locate, landmark needed": ("landmark", "address", "reschedule"),
}
_OPTIONS = {
    "en": {
        "reschedule": "Deliver again (within 3 days, not on Sunday)",
        "address": "Correct the address",
        "landmark": "Add a landmark",
        "prepaid": "Pay online instead of cash",
        "return": "Return the parcel",
    },
    "hi": {
        "reschedule": "दोबारा डिलीवरी (3 दिन के अंदर, रविवार को नहीं)",
        "address": "पता ठीक करना",
        "landmark": "पास का लैंडमार्क बताना",
        "prepaid": "नकद की जगह ऑनलाइन भुगतान",
        "return": "पार्सल वापस करना",
    },
    "hinglish": {
        "reschedule": "Dobara delivery (3 din ke andar, Sunday ko nahi)",
        "address": "Address theek karna",
        "landmark": "Paas ka landmark batana",
        "prepaid": "Cash ki jagah online payment",
        "return": "Parcel wapas karna",
    },
    "ta": {
        "reschedule": "மீண்டும் டெலிவரி (3 நாட்களுக்குள், ஞாயிறு தவிர)",
        "address": "முகவரியைத் திருத்துதல்",
        "landmark": "அருகிலுள்ள அடையாள இடத்தைச் சொல்லுதல்",
        "prepaid": "ரொக்கத்துக்குப் பதிலாக ஆன்லைனில் பணம் செலுத்துதல்",
        "return": "பார்சலைத் திருப்பி அனுப்புதல்",
    },
}
_PICK = {
    "en": "Send a number, or tell us in your own words.",
    "hi": "नंबर भेजें, या अपने शब्दों में बताएँ।",
    "hinglish": "Number bhejein, ya apne shabdon mein batayein.",
    "ta": "எண்ணை அனுப்புங்கள், அல்லது உங்கள் சொந்த வார்த்தைகளில் சொல்லுங்கள்.",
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
#: What the customer is told when a person changes their delivery, by the action.
_BY_TEAM = {
    "en": {
        "reschedule": "Our team has booked your delivery for {date}, {slot}.",
        "address": "Our team has updated your delivery address.",
        "landmark": "Our team has added the landmark to your address.",
        "prepaid": "Our team has changed your order to online payment. A payment link is on its way.",
        "return": "Our team has saved the return of your parcel. It will go back to the seller.",
    },
    "hi": {
        "reschedule": "हमारी टीम ने आपकी डिलीवरी {date}, {slot} के लिए बुक कर दी है।",
        "address": "हमारी टीम ने आपका डिलीवरी पता अपडेट कर दिया है।",
        "landmark": "हमारी टीम ने आपके पते में लैंडमार्क जोड़ दिया है।",
        "prepaid": "हमारी टीम ने आपके ऑर्डर को ऑनलाइन भुगतान में बदल दिया है। भुगतान का लिंक आ रहा है।",
        "return": "हमारी टीम ने आपके पार्सल की वापसी दर्ज कर दी है। यह विक्रेता के पास वापस जाएगा।",
    },
    "hinglish": {
        "reschedule": "Hamari team ne aapki delivery {date}, {slot} ke liye book kar di hai.",
        "address": "Hamari team ne aapka delivery address update kar diya hai.",
        "landmark": "Hamari team ne aapke address mein landmark add kar diya hai.",
        "prepaid": "Hamari team ne aapka order online payment par kar diya hai. Payment link aa raha "
        "hai.",
        "return": "Hamari team ne aapke parcel ka return save kar diya hai. Yeh seller ke paas "
        "wapas jayega.",
    },
    "ta": {
        "reschedule": "எங்கள் குழு உங்கள் டெலிவரியை {date}, {slot} நேரத்திற்குப் பதிவு செய்துள்ளது.",
        "address": "எங்கள் குழு உங்கள் டெலிவரி முகவரியைப் புதுப்பித்துள்ளது.",
        "landmark": "எங்கள் குழு உங்கள் முகவரியில் அடையாள இடத்தைச் சேர்த்துள்ளது.",
        "prepaid": "எங்கள் குழு உங்கள் ஆர்டரை ஆன்லைன் கட்டணத்திற்கு மாற்றியுள்ளது. கட்டண இணைப்பு "
        "வந்துகொண்டிருக்கிறது.",
        "return": "எங்கள் குழு உங்கள் பார்சலின் ரிட்டர்னைப் பதிவு செய்துள்ளது. அது விற்பனையாளருக்குத் "
        "திரும்பிச் செல்லும்.",
    },
}
_SLOTS = {
    "hi": {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम"},
    "hinglish": {"morning": "subah", "afternoon": "dopahar", "evening": "shaam"},
    "ta": {"morning": "காலை", "afternoon": "மதியம்", "evening": "மாலை"},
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
    r"|bhai|aayega|aayegi|chahte|bol|unko|usko|firse|fir|phir|phirse|dobara|kr|krdo|krna|krke|krte"
    r"|kardo|karwa|haa|aaj|bich|beech|baad|baje|liye|gaya|gayi|hua|hui|rha|rhi|mere|meri|tum"
    r"|kyo|kitna|kitni|chaiye|chahie|jaldi|lekin|agar|aur|bhi|sahi|kuch|dedo|paise|paisa|pehle)\b",
    re.IGNORECASE,
)
_ENGLISH = re.compile(
    r"\b(?:i|i'm|my|me|you|we|it|is|was|the|this|that|to|for|and|not|don't|can|will|please|want"
    r"|yes|no|when|why|what|where|deliver|tomorrow|today|return|cancel|correct|sorry"
    r"|must|should|need|between|before|after|delivered|have|has"
    r"|which|days|are|on|next|week|again|how|much|your)\b",
    re.IGNORECASE,
)


def written_in(text: str) -> str | None:
    """The language of a message; None if it does not show, as in "ok" or an address."""
    if re.search(r"[\u0b80-\u0bff]", text):
        return "ta"
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    if _HINGLISH.search(text):
        return "hinglish"
    return "en" if len(_ENGLISH.findall(text.replace("’", "'"))) >= 2 else None


def names_a_language(text: str) -> bool:
    """Whether a customer may be asking for another language: "Hindi", "reply in English"."""
    return bool(_NAMED.search(text))


def on_record(ndr: Mapping[str, Any]) -> str | None:
    """The customer's language in the TMS, if it has one that we write."""
    language = str((ndr.get("customer") or {}).get("preferred_language") or "").lower()
    return language if language in _FIRST else None


def by_team(language: str, action: str, *, date_iso: str = "", slot: str = "") -> str:
    """Tells the customer what a person changed. The address is not repeated."""
    date = "-".join(reversed(date_iso.split("-")))
    slot = _SLOTS.get(language, {}).get(slot, slot)
    return _BY_TEAM.get(language, _BY_TEAM[DEFAULT])[action].format(date=date, slot=slot)


def in_language(texts: Mapping[str, str], language: str) -> str:
    return texts.get(language) or texts[DEFAULT]


def _switch(language: str, languages: Collection[str]) -> str:
    others = [name for code, name in _NAMES.items() if code in languages and code != language]
    if not others:
        return ""
    names = f" {_OR[language]} ".join(filter(None, [", ".join(others[:-1]), others[-1]]))
    return _SWITCH[language].format(languages=names)


def _known(remark: str) -> str:
    """A courier's remark as it is written in the tables above."""
    return remark.strip().rstrip(".").lower()


def _why(language: str, reason_code: str, remark: str) -> str:
    known = _REMARKED[language].get(_known(remark))
    return known or _WHY[language].get(reason_code) or _WHY[language][""]


def offers(
    reason_code: str, allowed: Collection[str], *, cash: bool, remark: str = ""
) -> list[str]:
    """The actions to offer: only what the brand allows, and paying online only for a cash order."""
    can = [action for action in _OPTIONS[DEFAULT] if action in allowed]
    if not cash:
        can = [action for action in can if action != "prepaid"]
    fitting = _REMARK_OFFERS.get(_known(remark)) or _OFFERS.get(reason_code) or _OFFERS[""]
    return [action for action in fitting if action in can] or can


def first(
    language: str,
    *,
    brand: str,
    reason_code: str,
    remark: str = "",
    options: Collection[str] = (),
    languages: Collection[str] = tuple(_NAMES),
) -> str:
    language = language if language in _FIRST else DEFAULT
    why = _why(language, reason_code, remark)
    listed = [f"{n}. {_OPTIONS[language][option]}" for n, option in enumerate(options, 1)]
    return _FIRST[language].format(
        brand=brand or _NO_BRAND[language],
        why=why,
        options="\n".join(["", *listed, "", f"{_PICK[language]} "]) if listed else " ",
        switch=_switch(language, languages),
    )


def reminder(language: str, *, brand: str) -> str:
    language = language if language in _REMINDER else DEFAULT
    return _REMINDER[language].format(brand=brand or _NO_BRAND[language])
