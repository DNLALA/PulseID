from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime
from threading import Lock
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

try:
    import easyocr
except ImportError:  # pragma: no cover - optional dependency
    easyocr = None


MRZ_CLEAN_RE = re.compile(r"[^A-Z0-9<]")
DATE_RE = re.compile(r"\b(\d{4}[/-]\d{2}[/-]\d{2}|\d{2}[/-]\d{2}[/-]\d{2,4})\b")


@dataclass
class OcrLine:
    text: str
    confidence: float


@dataclass
class IdField:
    label: str
    value: str
    confidence: Optional[float]
    source: str


class IdVerificationEngine:
    def __init__(self) -> None:
        if easyocr is None:
            raise RuntimeError(
                "easyocr is required for ID verification. Install requirements.txt"
            )
        langs = os.getenv("OCR_LANGS", "en")
        lang_list = [lang.strip() for lang in langs.split(",") if lang.strip()]
        self._reader = easyocr.Reader(lang_list, gpu=False)
        self._lock = Lock()

    def read_text(self, image_bgr: np.ndarray) -> List[OcrLine]:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        with self._lock:
            results = self._reader.readtext(image_rgb)
        lines: List[OcrLine] = []
        for _bbox, text, confidence in results:
            if not text:
                continue
            lines.append(OcrLine(text=text.strip(), confidence=float(confidence)))
        return lines

    def extract_fields(self, lines: Iterable[OcrLine]) -> Tuple[List[IdField], List[str]]:
        raw_lines = [line.text for line in lines]
        normalized_lines = [normalize_mrz_line(line.text) for line in lines]
        fields: List[IdField] = []

        mrz_fields = parse_mrz(normalized_lines)
        fields.extend(mrz_fields)

        fields.extend(extract_generic_fields(lines))

        if not fields:
            fields = [
                IdField(
                    label="raw_line",
                    value=line.text,
                    confidence=line.confidence,
                    source="ocr",
                )
                for line in lines
            ]

        return fields, raw_lines


def normalize_mrz_line(text: str) -> str:
    cleaned = MRZ_CLEAN_RE.sub("", text.upper())
    return cleaned


def parse_mrz(lines: List[str]) -> List[IdField]:
    candidates = [line for line in lines if "<" in line and len(line) >= 25]
    td3 = [line for line in candidates if len(line) >= 40]
    fields: List[IdField] = []

    if len(td3) >= 2:
        line1, line2 = sorted(td3, key=len, reverse=True)[:2]
        fields.extend(parse_td3(line1, line2))
        return fields

    if len(candidates) >= 3:
        line1, line2, line3 = sorted(candidates, key=len, reverse=True)[:3]
        fields.extend(parse_td1(line1, line2, line3))
        return fields

    return fields


def parse_td3(line1: str, line2: str) -> List[IdField]:
    line1 = line1.ljust(44, "<")[:44]
    line2 = line2.ljust(44, "<")[:44]
    doc_code = line1[0:2].replace("<", "")
    issuer = line1[2:5].replace("<", "")
    names = line1[5:44]
    surname, given = split_mrz_name(names)

    document_number = line2[0:9].replace("<", "")
    nationality = line2[10:13].replace("<", "")
    birth_date = yyMMdd_to_iso(line2[13:19])
    sex = line2[20:21].replace("<", "")
    expiry_date = yyMMdd_to_iso(line2[21:27])

    return [
        IdField("document_type", doc_code, None, "mrz"),
        IdField("issuer", issuer, None, "mrz"),
        IdField("surname", surname, None, "mrz"),
        IdField("given_names", given, None, "mrz"),
        IdField("document_number", document_number, None, "mrz"),
        IdField("nationality", nationality, None, "mrz"),
        IdField("date_of_birth", birth_date, None, "mrz"),
        IdField("sex", sex, None, "mrz"),
        IdField("expiry_date", expiry_date, None, "mrz"),
    ]


def parse_td1(line1: str, line2: str, line3: str) -> List[IdField]:
    line1 = line1.ljust(30, "<")[:30]
    line2 = line2.ljust(30, "<")[:30]
    line3 = line3.ljust(30, "<")[:30]

    doc_code = line1[0:2].replace("<", "")
    issuer = line1[2:5].replace("<", "")
    document_number = line1[5:14].replace("<", "")
    birth_date = yyMMdd_to_iso(line2[0:6])
    sex = line2[7:8].replace("<", "")
    expiry_date = yyMMdd_to_iso(line2[8:14])
    nationality = line2[15:18].replace("<", "")
    surname, given = split_mrz_name(line3)

    return [
        IdField("document_type", doc_code, None, "mrz"),
        IdField("issuer", issuer, None, "mrz"),
        IdField("document_number", document_number, None, "mrz"),
        IdField("date_of_birth", birth_date, None, "mrz"),
        IdField("sex", sex, None, "mrz"),
        IdField("expiry_date", expiry_date, None, "mrz"),
        IdField("nationality", nationality, None, "mrz"),
        IdField("surname", surname, None, "mrz"),
        IdField("given_names", given, None, "mrz"),
    ]


def split_mrz_name(raw: str) -> Tuple[str, str]:
    raw = raw.replace("<", " ").strip()
    parts = [part for part in raw.split("  ") if part]
    if not parts:
        return "", ""
    surname = parts[0].replace("<", " ").strip()
    given = " ".join(parts[1:]).replace("<", " ").strip()
    return surname, given


def yyMMdd_to_iso(value: str) -> str:
    value = value.replace("<", "").strip()
    if len(value) != 6 or not value.isdigit():
        return value
    year = int(value[0:2])
    month = int(value[2:4])
    day = int(value[4:6])
    current_year = datetime.now().year % 100
    century = 2000 if year <= current_year else 1900
    return f"{century + year:04d}-{month:02d}-{day:02d}"


def extract_generic_fields(lines: Iterable[OcrLine]) -> List[IdField]:
    fields: List[IdField] = []
    for line in lines:
        text = line.text
        lower = text.lower()
        date_match = DATE_RE.search(text)
        date_value = date_match.group(1) if date_match else ""

        if "birth" in lower or "dob" in lower:
            if date_value:
                fields.append(IdField("date_of_birth", date_value, line.confidence, "ocr"))
            continue
        if "exp" in lower or "expiry" in lower or "valid" in lower:
            if date_value:
                fields.append(IdField("expiry_date", date_value, line.confidence, "ocr"))
            continue
        if "issue" in lower:
            if date_value:
                fields.append(IdField("issue_date", date_value, line.confidence, "ocr"))
            continue
        if "name" in lower and len(text.split()) > 1:
            fields.append(IdField("full_name", text, line.confidence, "ocr"))
            continue
        if "nationality" in lower:
            fields.append(IdField("nationality", text, line.confidence, "ocr"))
            continue
        if "id" in lower or "document" in lower or "license" in lower or "no" in lower:
            token = extract_document_number(text)
            if token:
                fields.append(IdField("document_number", token, line.confidence, "ocr"))

    return fields


def extract_document_number(text: str) -> str:
    tokens = re.findall(r"[A-Z0-9]{5,}", text.upper())
    return tokens[0] if tokens else ""
