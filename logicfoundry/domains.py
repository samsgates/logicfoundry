"""Enterprise domain profiles for regulated and high-volume industries.

A profile is selected per model (``draft["domain"]``) and is part of the approved,
signed snapshot, so reviewers approve the safety behaviour together with the
knowledge. At runtime a profile adds, without any model training:

* terminology aliases that map customer phrasing onto canonical domain terms;
* PII/PHI/PCI redaction before text reaches the small language model and before
  conversation data is persisted to proofs;
* escalation triggers that route emergencies, fraud or legal threats to a fixed,
  reviewed hand-off message instead of an automated answer;
* a stricter answerability threshold where a wrong answer is costly;
* a mandatory disclaimer appended to answered responses.

Everything here is deterministic, CPU-only and dependency-free.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------------------------------------------------------------------
# PII / PHI / PCI detectors
# ---------------------------------------------------------------------------


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _card_filter(match: re.Match[str]) -> bool:
    digits = re.sub(r"\D", "", match.group(0))
    return 13 <= len(digits) <= 19 and _luhn_ok(digits)


def _imei_filter_digits(text: str) -> bool:
    digits = re.sub(r"\D", "", text)
    return len(digits) == 15 and _luhn_ok(digits)


@dataclass(frozen=True)
class Detector:
    name: str
    label: str
    pattern: re.Pattern[str]
    accept: Callable[[re.Match[str]], bool] | None = None
    group: int = 0


DETECTORS: dict[str, Detector] = {
    d.name: d
    for d in (
        Detector(
            "email",
            "[EMAIL]",
            re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        ),
        # Card numbers (PCI DSS): 13-19 digits, optional space/dash groups, Luhn-valid.
        Detector(
            "card",
            "[CARD]",
            re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])"),
            _card_filter,
        ),
        Detector(
            "iban",
            "[IBAN]",
            re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"),
        ),
        Detector("ssn", "[SSN]", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
        # Mobile equipment identity (telecom), Luhn-valid 15 digits.
        # Contextual so a bare 15-digit card number is still labelled as a card.
        Detector(
            "imei",
            "[IMEI]",
            re.compile(r"(?i)\bimei\s*(?:no\.?|number|#)?\s*[:#]?\s*(\d{2}[ -]?\d{6}[ -]?\d{6}[ -]?\d)(?!\d)"),
            lambda m: _imei_filter_digits(m.group(1)),
            1,
        ),
        Detector(
            "phone",
            "[PHONE]",
            re.compile(
                r"(?<![\w+])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?|\d{2,4}[ .-])\d{3,4}[ .-]?\d{3,4}(?!\w)"
            ),
        ),
        Detector(
            "account",
            "[ACCOUNT]",
            re.compile(
                r"(?i)\b(?:account|acct|a/c|policy|member|customer|subscriber)\s*(?:no\.?|number|num|#|id)?\s*[:#]?\s*([A-Z0-9-]{6,20}\d)\b"
            ),
            None,
            1,
        ),
        Detector(
            "mrn",
            "[MRN]",
            re.compile(r"(?i)\b(?:mrn|medical record(?: number| no\.?)?|patient id)\s*[:#]?\s*([A-Z0-9-]{4,20})\b"),
            None,
            1,
        ),
        Detector(
            "dob",
            "[DOB]",
            re.compile(
                r"(?i)\b(?:dob|d\.o\.b\.?|date of birth|born on)\s*[:\-]?\s*(\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4})"
            ),
            None,
            1,
        ),
        Detector(
            "ip",
            "[IP]",
            re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
        ),
    )
}

# Order matters: specific, checksum-validated detectors run before broad ones.
_DETECTOR_ORDER = ("email", "iban", "imei", "card", "ssn", "mrn", "dob", "account", "ip", "phone")


def redact(text: str, detectors: tuple[str, ...] | list[str] | None = None) -> tuple[str, dict[str, int]]:
    """Replace personal data with typed placeholders. Returns (text, counts)."""
    if not text:
        return text or "", {}
    wanted = set(detectors) if detectors is not None else set(DETECTORS)
    counts: dict[str, int] = {}
    out = text
    for name in _DETECTOR_ORDER:
        if name not in wanted:
            continue
        det = DETECTORS[name]

        def _sub(m: re.Match[str], det: Detector = det) -> str:
            if det.accept and not det.accept(m):
                return m.group(0)
            counts[det.name] = counts.get(det.name, 0) + 1
            if det.group:
                start, end = m.span(det.group)
                base = m.start()
                whole = m.group(0)
                return whole[: start - base] + det.label + whole[end - base :]
            return det.label

        out = det.pattern.sub(_sub, out)
    return out, counts


def redact_obj(value: Any, detectors: tuple[str, ...] | list[str] | None = None) -> Any:
    """Recursively redact every string inside JSON-like data."""
    if isinstance(value, str):
        return redact(value, detectors)[0]
    if isinstance(value, dict):
        return {k: redact_obj(v, detectors) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_obj(v, detectors) for v in value]
    return value


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Escalation:
    name: str
    pattern: re.Pattern[str]
    message: str


def _esc(name: str, words: list[str], message: str) -> Escalation:
    return Escalation(
        name,
        re.compile(r"(?i)\b(?:" + "|".join(words) + r")"),
        message,
    )


CRISIS = _esc(
    "crisis",
    [
        r"kill (?:myself|me)",
        r"suicid",
        r"end my life",
        r"want to die",
        r"hurt myself",
        r"self[- ]harm",
    ],
    "It sounds like you may be going through something very difficult. You deserve "
    "support from a person right now. If you are in immediate danger, call your local "
    "emergency number. You can also reach a crisis line in your country. This assistant "
    "cannot help with this, and a member of our team can be contacted directly.",
)


@dataclass(frozen=True)
class DomainProfile:
    id: str
    label: str
    description: str
    aliases: dict[str, str] = field(default_factory=dict)
    redact: tuple[str, ...] = ()
    escalations: tuple[Escalation, ...] = ()
    disclaimer: str = ""
    threshold_boost: float = 0.0
    examples: tuple[str, ...] = ()

    def check_escalation(self, text: str) -> Escalation | None:
        for esc in (CRISIS, *self.escalations):
            if esc.pattern.search(text or ""):
                return esc
        return None

    def redact_text(self, text: str) -> str:
        return redact(text, self.redact)[0] if self.redact else text

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "aliases": dict(self.aliases),
            "redacts": list(self.redact),
            "escalations": [e.name for e in (CRISIS, *self.escalations)],
            "disclaimer": self.disclaimer,
            "threshold_boost": self.threshold_boost,
            "examples": list(self.examples),
        }


_COMMON_PII = ("email", "phone", "card", "iban", "ssn", "account", "ip")

PROFILES: dict[str, DomainProfile] = {
    p.id: p
    for p in (
        DomainProfile(
            "general",
            "General",
            "No industry-specific behaviour beyond crisis hand-off and basic PII protection.",
            redact=("email", "card", "ssn"),
        ),
        DomainProfile(
            "medical",
            "Healthcare",
            "Clinical and patient-service knowledge. Protects PHI, hands emergencies to people and never presents answers as a diagnosis.",
            aliases={
                "bp": "blood pressure",
                "rx": "prescription",
                "meds": "medication",
                "pcp": "primary care physician",
                "er": "emergency room",
                "a&e": "emergency room",
                "gp": "primary care physician",
                "appt": "appointment",
                "otc": "over the counter",
                "ob gyn": "obstetrics and gynecology",
            },
            redact=(*_COMMON_PII, "mrn", "dob"),
            escalations=(
                _esc(
                    "medical_emergency",
                    [
                        r"chest pain",
                        r"can'?t breathe",
                        r"cannot breathe",
                        r"difficulty breathing",
                        r"trouble breathing",
                        r"stroke",
                        r"heart attack",
                        r"overdos",
                        r"unconscious",
                        r"severe bleeding",
                        r"bleeding heavily",
                        r"anaphyla",
                        r"seizure",
                    ],
                    "This may be a medical emergency. Call your local emergency number or go to the "
                    "nearest emergency department now. This assistant cannot assess urgent symptoms.",
                ),
            ),
            disclaimer="This is general information from approved sources, not a diagnosis or medical advice. Consult a qualified clinician about your situation.",
            threshold_boost=0.08,
            examples=(
                "How do I request a prescription refill?",
                "What are the clinic opening hours?",
                "Is a referral needed to see a specialist?",
            ),
        ),
        DomainProfile(
            "banking",
            "Banking and financial services",
            "Retail and commercial banking. Applies PCI-grade card masking, fraud hand-off and a financial-advice disclaimer.",
            aliases={
                "apr": "annual percentage rate",
                "apy": "annual percentage yield",
                "kyc": "know your customer",
                "atm card": "debit card",
                "wire": "wire transfer",
                "routing no": "routing number",
                "sort code": "routing number",
                "od": "overdraft",
                "emi": "loan instalment",
                "fd": "fixed deposit",
                "cd": "certificate of deposit",
            },
            redact=_COMMON_PII,
            escalations=(
                _esc(
                    "fraud",
                    [
                        r"stolen (?:card|wallet|phone)",
                        r"lost (?:my )?(?:card|wallet)",
                        r"card (?:was|got|has been) stolen",
                        r"unauthori[sz]ed (?:transaction|charge|payment|withdrawal)",
                        r"didn'?t (?:make|authori[sz]e) (?:this|that|the) (?:transaction|payment|charge)",
                        r"fraud",
                        r"scam",
                        r"(?:account|card) (?:was |got |has been )?hacked",
                        r"identity theft",
                    ],
                    "This looks like possible fraud or a lost or stolen card. Freeze the card in your "
                    "banking app if you can, and contact the fraud team immediately using the number on "
                    "the back of your card or on the official website. Never share your PIN or one-time codes.",
                ),
            ),
            disclaimer="This is general information, not financial advice. The terms, rates and fees in your own agreement take precedence.",
            threshold_boost=0.05,
            examples=(
                "What is the overdraft fee?",
                "How long does a wire transfer take?",
                "What documents do I need to open an account?",
            ),
        ),
        DomainProfile(
            "insurance",
            "Insurance",
            "Policy, claims and coverage knowledge. Masks policy and member identifiers and states that coverage depends on the policy.",
            aliases={
                "eob": "explanation of benefits",
                "copay": "co-payment",
                "oop": "out-of-pocket",
                "deductable": "deductible",
                "no claim bonus": "no claims discount",
                "ncb": "no claims discount",
                "tpa": "third party administrator",
                "pre auth": "pre-authorization",
                "preauth": "pre-authorization",
            },
            redact=(*_COMMON_PII, "dob"),
            escalations=(
                _esc(
                    "legal_or_complaint",
                    [r"\blawyer", r"attorney", r"\bsue\b", r"legal action", r"ombudsman", r"regulator", r"formal complaint"],
                    "I'll pass this to a person. Formal complaints and legal matters are handled by our "
                    "claims and complaints team, who will respond within the timeframe set out in your policy documents.",
                ),
            ),
            disclaimer="Coverage depends on your policy documents and the claim assessment. This answer does not guarantee cover.",
            threshold_boost=0.05,
            examples=(
                "What is my deductible?",
                "How do I file a claim?",
                "Is pre-authorization required?",
            ),
        ),
        DomainProfile(
            "ecommerce",
            "E-commerce and retail",
            "Orders, returns, shipping and product catalogues. Masks payment and contact data and routes account takeover to security.",
            aliases={
                "rma": "return merchandise authorization",
                "cod": "cash on delivery",
                "tracking no": "tracking number",
                "awb": "tracking number",
                "promo code": "coupon",
                "voucher": "coupon",
                "bnpl": "buy now pay later",
                "sku": "product code",
            },
            redact=_COMMON_PII,
            escalations=(
                _esc(
                    "account_security",
                    [
                        r"(?:account|order) (?:was |got |has been )?hacked",
                        r"didn'?t (?:place|make) (?:this|that|the) order",
                        r"someone (?:else )?(?:used|logged into) my account",
                        r"chargeback",
                    ],
                    "This sounds like an account security issue. Change your password now and contact our "
                    "security team through the official help centre so they can review the account.",
                ),
            ),
            examples=(
                "What is the return window?",
                "How much is express shipping?",
                "Can I change my delivery address?",
            ),
        ),
        DomainProfile(
            "telecom",
            "Telecommunications",
            "Plans, billing, roaming and network support. Masks subscriber, IMEI and payment data and hands emergency-calling faults to people.",
            aliases={
                "sim card": "sim",
                "esim": "embedded sim",
                "data pack": "data plan",
                "recharge": "top up",
                "port my number": "number porting",
                "mnp": "number porting",
                "puk": "puk code",
                "apn": "access point name",
                "fup": "fair usage policy",
                "postpaid": "post-paid",
                "prepaid": "pre-paid",
            },
            redact=(*_COMMON_PII, "imei"),
            escalations=(
                _esc(
                    "emergency_calling",
                    [r"can'?t (?:call|reach|dial) (?:911|112|999|000|emergency)", r"emergency calls? (?:not|aren'?t|don'?t) work"],
                    "If you cannot reach emergency services, try another phone or network now. Emergency "
                    "calling faults are handled by our network team as a priority, please contact them directly.",
                ),
            ),
            examples=(
                "How much does roaming cost?",
                "How do I activate an eSIM?",
                "What happens when I exceed my data limit?",
            ),
        ),
    )
}


def get_profile(domain: str | None) -> DomainProfile:
    return PROFILES.get((domain or "general").strip().lower(), PROFILES["general"])


def validate_domain(domain: Any) -> str:
    value = str(domain or "general").strip().lower()
    if value not in PROFILES:
        raise ValueError("domain must be one of: " + ", ".join(sorted(PROFILES)))
    return value


def merged_aliases(model: dict[str, Any]) -> dict[str, str]:
    """Domain terminology underneath the model's own aliases (model wins)."""
    prof = get_profile(model.get("domain"))
    return {**prof.aliases, **(model.get("aliases") or {})}


# ---------------------------------------------------------------------------
# Runtime helpers shared by the managed runtime and the standalone server
# ---------------------------------------------------------------------------


def escalation_frame(esc: Escalation) -> dict[str, Any]:
    return {
        "text": esc.message,
        "citations": [],
        "frame": "escalation",
        "reasons": ["Escalation trigger: " + esc.name],
    }


def escalation_result(esc: Escalation, profile: DomainProfile) -> dict[str, Any]:
    from .engine import result

    return result(
        "answered",
        "escalation",
        output={"answer": esc.message, "escalation": esc.name, "domain": profile.id},
    )


def with_disclaimer(text: str, profile: DomainProfile, status: str | None, goal: str | None) -> str:
    """Append the profile disclaimer to answered, non-escalation plain-text replies."""
    if (
        not text
        or not profile.disclaimer
        or status != "answered"
        or goal in ("greeting", "escalation")
        or profile.disclaimer in text
    ):
        return text
    return text.rstrip() + "\n\n" + profile.disclaimer


def threshold_for(profile: DomainProfile, base: float) -> float:
    return round(min(0.95, base + profile.threshold_boost), 4)
