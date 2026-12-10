"""Typed domain models for normalized Swiggy Instamart MCP data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

SafetyLevel = Literal["read_only", "cart_write", "blocked"]


@dataclass(frozen=True)
class DiscoveredTool:
    """Metadata describing an MCP tool exposed by the server."""

    name: str
    description: str
    input_schema: dict[str, Any]
    required_params: list[str]
    optional_params: list[str]
    safety_level: SafetyLevel


@dataclass(frozen=True)
class NormalizedAddress:
    """Redacted delivery address summary safe for logs and UI display."""

    address_id: str
    label: str | None = None
    area_summary: str | None = None
    is_default: bool | None = None
    serviceable: bool | None = None


@dataclass(frozen=True)
class NormalizedProduct:
    """Normalized product representation using only fields actually returned."""

    product_id: str
    name: str
    brand: str | None = None
    quantity_or_size: str | None = None
    price_inr: float | None = None
    discounted_price_inr: float | None = None
    unit_level_price: str | None = None
    in_stock: bool | None = None
    delivery_eta: str | None = None
    spin_id: str | None = None
    sku_id: str | None = None
    max_quantity: int | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizedCartItem:
    """Normalized line item inside an Instamart shopping cart."""

    product_id: str
    name: str
    quantity: int
    quantity_or_size: str | None = None
    unit_price_inr: float | None = None
    line_total_inr: float | None = None


@dataclass(frozen=True)
class NormalizedCartSummary:
    """Normalized cart summary and bill breakdown without fabricated fields."""

    items: list[NormalizedCartItem] = field(default_factory=list)
    subtotal_inr: float | None = None
    delivery_fee_inr: float | None = None
    handling_fee_inr: float | None = None
    discount_inr: float | None = None
    extra_charges_inr: dict[str, float] = field(default_factory=dict)
    total_payable_inr: float | None = None
    estimated_delivery_time: str | None = None
    selected_address_id: str | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)
