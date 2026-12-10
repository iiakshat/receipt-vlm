import datetime as dt
import re
from typing import Any, Literal, Optional

from dateutil import parser as dateparser
from pydantic import BaseModel, ConfigDict, Field, field_validator


def to_number(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = re.sub(r"[^\d.,-]", "", str(value))
    if not re.search(r"\d", s):
        return None
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", s):
        s = re.sub(r"[.,]", "", s)
    elif re.search(r"[.,]\d{1,2}$", s):
        s = re.sub(r"[.,](?=.*[.,])", "", s).replace(",", ".")
    else:
        s = re.sub(r"[.,]", "", s)
    try:
        return float(s)
    except ValueError:
        return None


def to_iso_date(value):
    if not value:
        return None
    s = str(value).strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            return dt.date.fromisoformat(s).isoformat()
        return dateparser.parse(s, dayfirst=True).date().isoformat()
    except (ValueError, OverflowError):
        return None


class LineItem(BaseModel):
    name: str
    qty: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None

    @field_validator("qty", "unit_price", "amount", mode="before")
    @classmethod
    def _number(cls, v):
        return to_number(v)


class Receipt(BaseModel):
    store_name: Optional[str] = None
    date: Optional[str] = None
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    total: Optional[float] = None

    @field_validator("subtotal", "tax", "total", mode="before")
    @classmethod
    def _number(cls, v):
        return to_number(v)

    @field_validator("date", mode="before")
    @classmethod
    def _date(cls, v):
        return to_iso_date(v)

    @field_validator("store_name", mode="before")
    @classmethod
    def _text(cls, v):
        return v.strip() or None if isinstance(v, str) else v

    @field_validator("line_items", mode="before")
    @classmethod
    def _items(cls, v):
        return [i for i in (v or []) if isinstance(i, LineItem) or (isinstance(i, dict) and i.get("name"))]


class ExtractionResponse(Receipt):
    model_config = ConfigDict(populate_by_name=True)
    verification: dict[str, Literal["verified", "unverified", "not_found"]] = Field(
        default_factory=dict, alias="_verification")
    checks: dict[str, Any] = Field(default_factory=dict, alias="_checks")
