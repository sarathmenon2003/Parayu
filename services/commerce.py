"""Lightweight commerce provider interface and Swiggy Instamart service layer."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Protocol, runtime_checkable

from integrations.swiggy.client import SwiggyInstamartMCPClient, redact_address_payload
from integrations.swiggy.exceptions import (
    AddressRequiredError,
    ConcurrentCartModificationError,
    SyncApprovalError,
    ToolPermissionError,
)
from integrations.swiggy.models import (
    DiscoveredTool,
    NormalizedAddress,
    NormalizedCartItem,
    NormalizedCartSummary,
    NormalizedProduct,
)
from services.search_ranker import ParsedQueryIntent, filter_and_rank_products, parse_query_intent
from services.session_state import CommerceSessionState, compute_cart_fingerprint


@runtime_checkable
class CommerceProvider(Protocol):
    """Minimal provider contract so voice tools stay decoupled from platform details."""

    async def get_addresses(self) -> list[NormalizedAddress]:
        ...

    async def search_products(self, query: str, *, address_id: str | None = None) -> list[NormalizedProduct]:
        ...

    async def get_cart(self, *, address_id: str | None = None) -> NormalizedCartSummary:
        ...

    async def get_cart_summary(self, *, address_id: str | None = None) -> NormalizedCartSummary:
        ...


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.replace("₹", "").replace("Rs.", "").replace(",", "").strip()
        try:
            return float(cleaned)
        except ValueError:
            return None
    if isinstance(value, dict):
        nested = _first_present(value, "value", "amount", "units", "price")
        return _to_float(nested)
    return None


def _to_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value.strip()))
        except ValueError:
            return default
    return default


def _format_sla(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        num = value.get("value")
        unit = value.get("unit")
        if num is not None and unit:
            return f"{num} {str(unit).lower()}"
        if num is not None:
            return str(num)
    return None


_UNSAFE_ADDRESS_SEGMENT_RE = re.compile(
    r"\b(flat|floor|house|door|plot|room|apt|apartment|bhk|block|tower|villa|gate|lane|street|road|rd|near|opp|opposite|behind)\b",
    re.IGNORECASE,
)


def _extract_broad_area_from_address_line(raw_line: Any) -> str | None:
    """Extract only broad locality/city/state/pincode from a full Swiggy addressLine.

    Never returns leading flat, house, building, street, or phone details.
    """
    if not isinstance(raw_line, str) or not raw_line.strip():
        return None
    parts = [p.strip() for p in raw_line.split(",") if p.strip()]
    if parts and parts[-1].lower() in {"india", "in"}:
        parts = parts[:-1]
    if len(parts) < 3:
        return None

    tail = parts[-3:] if len(parts) >= 4 else parts[-2:]
    safe_segments: list[str] = []
    for seg in tail:
        cleaned = re.sub(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b", "", seg).strip()
        if not cleaned or "@" in cleaned:
            continue
        # Drop pure house/door numbers like "12/4" or "402" while keeping "Kerala 682030"
        if re.fullmatch(r"[\d/\-#]+", cleaned):
            continue
        if _UNSAFE_ADDRESS_SEGMENT_RE.search(cleaned):
            continue
        if safe_segments and safe_segments[-1].lower() == cleaned.lower():
            continue
        safe_segments.append(cleaned)
    return ", ".join(safe_segments) if safe_segments else None


def normalize_addresses_payload(payload: Any) -> list[NormalizedAddress]:
    """Normalize diverse MCP address list responses without fabricating fields."""
    raw_list: list[dict[str, Any]] = []
    default_id: str | None = None

    if isinstance(payload, dict):
        resolution = payload.get("resolution") if isinstance(payload.get("resolution"), dict) else {}
        default_id_raw = _first_present(
            payload, "defaultAddressId", "selectedAddressId", "default_address_id"
        ) or _first_present(resolution, "defaultAddressId", "selectedAddressId")
        if default_id_raw is not None:
            default_id = str(default_id_raw)
        for key in ("addresses", "data", "items", "results"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                raw_list = [x for x in candidate if isinstance(x, dict)]
                break
            if isinstance(candidate, dict):
                nested = _first_present(candidate, "addresses", "items", "list")
                if isinstance(nested, list):
                    raw_list = [x for x in nested if isinstance(x, dict)]
                    break
    elif isinstance(payload, list):
        raw_list = [x for x in payload if isinstance(x, dict)]

    normalized: list[NormalizedAddress] = []
    for entry in raw_list:
        safe = redact_address_payload(entry)
        addr_id = _first_present(entry, "id", "addressId", "address_id")
        if addr_id is None:
            continue
        addr_id_str = str(addr_id)
        area_parts = [
            str(safe[k])
            for k in ("area", "locality", "city", "pincode", "postalCode")
            if safe.get(k) not in (None, "")
        ]
        area_summary = (
            ", ".join(area_parts)
            if area_parts
            else _extract_broad_area_from_address_line(entry.get("addressLine"))
        )
        is_default = safe.get("is_default")
        if is_default is None:
            is_default = safe.get("default")
        if is_default is None and default_id is not None:
            is_default = addr_id_str == default_id

        serviceable = _first_present(safe, "serviceable", "isServiceable")
        normalized.append(
            NormalizedAddress(
                address_id=addr_id_str,
                label=_first_present(safe, "annotation", "addressCategory", "label"),
                area_summary=area_summary,
                is_default=bool(is_default) if is_default is not None else None,
                serviceable=bool(serviceable) if serviceable is not None else None,
            )
        )
    return normalized


def normalize_products_payload(payload: Any) -> list[NormalizedProduct]:
    """Normalize MCP product search responses (expanding Instamart variations) without fabricating fields."""
    raw_items: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        for key in ("products", "items", "results", "widgets", "data"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                raw_items = [x for x in candidate if isinstance(x, dict)]
                break
            if isinstance(candidate, dict):
                nested = _first_present(candidate, "products", "items", "results")
                if isinstance(nested, list):
                    raw_items = [x for x in nested if isinstance(x, dict)]
                    break
    elif isinstance(payload, list):
        raw_items = [x for x in payload if isinstance(x, dict)]

    results: list[NormalizedProduct] = []
    for entry in raw_items:
        pid = _first_present(entry, "productId", "product_id", "id", "itemId", "parentProductId")
        base_name = _first_present(entry, "displayName", "name", "display_name", "title", "productName")
        base_brand = _first_present(entry, "brand", "brandName", "brand_name")
        variations = entry.get("variations")

        if isinstance(variations, list) and variations:
            for var in variations:
                if not isinstance(var, dict):
                    continue
                price_block = var.get("price") if isinstance(var.get("price"), dict) else {}
                mrp = _to_float(
                    _first_present(price_block, "mrp", "store_price", "price")
                    or _first_present(var, "mrp", "price_inr", "price")
                )
                offer = _to_float(
                    _first_present(price_block, "offerPrice", "offer_price", "final_price")
                    or _first_present(var, "offerPrice", "offer_price", "discounted_price")
                )
                in_stock_raw = _first_present(
                    var, "isInStockAndAvailable", "variantInStock", "inStock", "in_stock", "available"
                )
                if in_stock_raw is None:
                    in_stock_raw = _first_present(entry, "inStock", "in_stock", "isAvail")
                var_name = _first_present(var, "displayName", "name") or base_name or pid
                results.append(
                    NormalizedProduct(
                        product_id=str(pid or var.get("spinId") or var_name),
                        name=str(var_name),
                        brand=_first_present(var, "brandName", "brand") or base_brand,
                        quantity_or_size=_first_present(
                            var, "quantityDescription", "quantity", "weight", "packSize", "pack_size", "unit"
                        ),
                        price_inr=mrp,
                        discounted_price_inr=offer if offer is not None and offer != mrp else None,
                        unit_level_price=_first_present(price_block, "unitLevelPrice"),
                        in_stock=bool(in_stock_raw) if in_stock_raw is not None else None,
                        delivery_eta=_format_sla(_first_present(var, "sla", "eta", "delivery_eta")),
                        spin_id=str(var["spinId"]) if var.get("spinId") is not None else None,
                        sku_id=str(var["skuId"]) if var.get("skuId") is not None else None,
                        max_quantity=_to_int(var.get("maxQuantity"), default=0) if var.get("maxQuantity") is not None else None,
                        raw_metadata={"productId": pid, "variation": var},
                    )
                )
            continue

        if pid is None and base_name is None:
            continue

        price_block = entry.get("price") if isinstance(entry.get("price"), dict) else {}
        mrp = _to_float(
            _first_present(entry, "mrp", "price_inr", "price", "store_price")
            or _first_present(price_block, "mrp", "store_price", "price")
        )
        offer = _to_float(
            _first_present(entry, "offer_price", "offerPrice", "discounted_price", "selling_price", "final_price")
            or _first_present(price_block, "offer_price", "offerPrice", "final_price")
        )
        in_stock_raw = _first_present(entry, "inStock", "in_stock", "available", "isAvailable")
        results.append(
            NormalizedProduct(
                product_id=str(pid or base_name),
                name=str(base_name or pid),
                brand=base_brand,
                quantity_or_size=_first_present(
                    entry, "quantityDescription", "quantity", "weight", "pack_size", "packSize", "unit"
                ),
                price_inr=mrp,
                discounted_price_inr=offer if offer is not None and offer != mrp else None,
                in_stock=bool(in_stock_raw) if in_stock_raw is not None else None,
                delivery_eta=_format_sla(_first_present(entry, "sla", "eta", "delivery_eta", "deliveryTime")),
                spin_id=str(entry["spinId"]) if entry.get("spinId") is not None else None,
                sku_id=str(entry["skuId"]) if entry.get("skuId") is not None else None,
                raw_metadata=entry,
            )
        )
    return results


def normalize_cart_payload(payload: Any) -> NormalizedCartSummary:
    """Normalize MCP cart response into items and bill fields without inventing missing numbers."""
    if not isinstance(payload, dict):
        return NormalizedCartSummary(raw_metadata={"raw": payload})

    container = payload.get("cart") if isinstance(payload.get("cart"), dict) else payload
    raw_items = _first_present(container, "items", "cart_items", "cartItems", "lineItems") or []
    items: list[NormalizedCartItem] = []
    if isinstance(raw_items, list):
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            pid = _first_present(entry, "productId", "product_id", "itemId", "id", "spinId", "skuId") or "unknown"
            name = _first_present(entry, "itemName", "name", "productName", "title") or str(pid)
            qty = _to_int(_first_present(entry, "quantity", "qty", "count"), default=0)
            unit_price = _to_float(_first_present(entry, "discountedFinalPrice", "unit_price", "price", "mrp", "selling_price"))
            line_total = _to_float(_first_present(entry, "total", "subtotal", "final_price", "line_total"))
            if line_total is None and unit_price is not None and qty > 0:
                line_total = unit_price * qty
            items.append(
                NormalizedCartItem(
                    product_id=str(pid),
                    name=str(name),
                    quantity=qty,
                    quantity_or_size=_first_present(entry, "itemVariant", "weight", "pack_size", "unit", "quantity_label"),
                    unit_price_inr=unit_price,
                    line_total_inr=line_total,
                )
            )

    bill = _first_present(container, "billBreakdown", "bill", "bill_details", "billDetails", "charges", "summary")
    bill_map = bill if isinstance(bill, dict) else container

    subtotal = _to_float(_first_present(bill_map, "item_total", "itemTotal", "subtotal", "items_total"))
    delivery_fee = _to_float(_first_present(bill_map, "delivery_fee", "deliveryFee", "delivery_charge"))
    handling_fee = _to_float(_first_present(bill_map, "handling_fee", "handlingFee", "handling_charge"))
    discount = _to_float(_first_present(bill_map, "discount", "total_discount", "coupon_discount"))
    extra_charges: dict[str, float] = {}

    line_items = bill_map.get("lineItems") if isinstance(bill_map, dict) else None
    if isinstance(line_items, list):
        for row in line_items:
            if not isinstance(row, dict):
                continue
            label = str(row.get("label") or "").strip()
            raw_val = row.get("value")
            val = 0.0 if isinstance(raw_val, str) and raw_val.strip().lower() == "free" else _to_float(raw_val)
            if not label or val is None:
                continue
            low = label.lower()
            if "item total" in low or low == "subtotal":
                subtotal = val
            elif "delivery" in low:
                delivery_fee = val
            elif "handling" in low:
                handling_fee = val
            elif "discount" in low:
                discount = val
            else:
                extra_charges[label] = val

    to_pay = _to_float(_first_present(bill_map, "to_pay", "toPay", "total", "final_amount", "grand_total"))
    if to_pay is None:
        to_pay = _to_float(_first_present(container, "cartTotalAmount"))

    addr_details = container.get("selectedAddressDetails") if isinstance(container.get("selectedAddressDetails"), dict) else {}
    selected_addr = _first_present(container, "selectedAddress", "addressId", "selectedAddressId", "address_id") or _first_present(addr_details, "id")

    return NormalizedCartSummary(
        items=items,
        subtotal_inr=subtotal,
        delivery_fee_inr=delivery_fee,
        handling_fee_inr=handling_fee,
        discount_inr=discount,
        extra_charges_inr=extra_charges,
        total_payable_inr=to_pay,
        estimated_delivery_time=_format_sla(_first_present(container, "sla", "eta", "delivery_eta", "estimatedDeliveryTime")),
        selected_address_id=str(selected_addr) if selected_addr is not None else None,
        raw_metadata=payload,
    )


class SwiggyInstamartProvider:
    """High-level commerce service wrapping ``SwiggyInstamartMCPClient``."""

    def __init__(self, client: SwiggyInstamartMCPClient) -> None:
        self.client = client
        self._discovered: dict[str, DiscoveredTool] = {}

    async def __aenter__(self) -> SwiggyInstamartProvider:
        await self.client.connect()
        try:
            await self.discover_tools()
        except Exception:
            await self.close()
            raise
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self.client.close()

    async def discover_tools(self) -> list[DiscoveredTool]:
        tools = await self.client.discover_tools()
        self._discovered = {t.name: t for t in tools}
        return tools

    def _build_args(self, tool_name: str, candidate_values: dict[str, Any]) -> dict[str, Any]:
        """Map known argument aliases to the actual discovered MCP inputSchema."""
        tool = self._discovered.get(tool_name)
        if tool is None or not tool.input_schema:
            return {k: v for k, v in candidate_values.items() if v is not None}

        props = tool.input_schema.get("properties")
        if not isinstance(props, dict):
            return {k: v for k, v in candidate_values.items() if v is not None}

        mapped: dict[str, Any] = {}
        for prop_name in props:
            if prop_name in candidate_values and candidate_values[prop_name] is not None:
                mapped[prop_name] = candidate_values[prop_name]
        return mapped

    async def get_addresses(self) -> list[NormalizedAddress]:
        args = self._build_args("get_addresses", {"page": 1, "pageSize": 10})
        raw = await self.client.call_tool("get_addresses", args)
        return normalize_addresses_payload(raw)

    async def resolve_address_id(self, address_id: str | None = None) -> str:
        if address_id:
            return address_id
        addresses = await self.get_addresses()
        if not addresses:
            raise AddressRequiredError("No saved Swiggy delivery addresses found for this account.")
        for addr in addresses:
            if addr.is_default:
                return addr.address_id
        return addresses[0].address_id

    async def search_products(self, query: str, *, address_id: str | None = None) -> list[NormalizedProduct]:
        resolved_addr = await self.resolve_address_id(address_id)
        args = self._build_args(
            "search_products",
            {
                "query": query,
                "searchQuery": query,
                "keyword": query,
                "selectedAddressId": resolved_addr,
                "addressId": resolved_addr,
                "address_id": resolved_addr,
            },
        )
        raw = await self.client.call_tool("search_products", args)
        return normalize_products_payload(raw)

    async def get_cart(self, *, address_id: str | None = None) -> NormalizedCartSummary:
        resolved_addr = address_id or await self.resolve_address_id(None)
        args = self._build_args(
            "get_cart",
            {
                "selectedAddressId": resolved_addr,
                "addressId": resolved_addr,
                "address_id": resolved_addr,
            },
        )
        raw = await self.client.call_tool("get_cart", args)
        return normalize_cart_payload(raw)

    async def get_cart_summary(self, *, address_id: str | None = None) -> NormalizedCartSummary:
        return await self.get_cart(address_id=address_id)

    async def prepare_cart(
        self,
        desired_items: list[dict[str, Any]],
        *,
        address_id: str | None = None,
        preserve_existing: bool = True,
    ) -> NormalizedCartSummary:
        """Prepare cart items using Swiggy's full-list ``update_cart`` contract.

        Requires ``client.allow_cart_mutations=True`` (otherwise raises
        ``ToolPermissionError``). Never places orders or initiates payment.
        """
        resolved_addr = await self.resolve_address_id(address_id)
        merged: dict[tuple[str, str | None], dict[str, Any]] = {}

        if preserve_existing:
            existing_raw = await self.client.call_tool("get_cart", {})
            raw_container = (
                existing_raw.get("cart")
                if isinstance(existing_raw, dict) and isinstance(existing_raw.get("cart"), dict)
                else existing_raw
            )
            existing_items = raw_container.get("items", []) if isinstance(raw_container, dict) else []
            for entry in existing_items:
                if not isinstance(entry, dict) or not entry.get("spinId"):
                    continue
                spin_id = str(entry["spinId"])
                sku_id = str(entry["skuId"]) if entry.get("skuId") is not None else None
                qty = _to_int(entry.get("quantity"), default=1)
                if qty > 0:
                    item_obj: dict[str, Any] = {"spinId": spin_id, "quantity": qty}
                    if sku_id is not None:
                        item_obj["skuId"] = sku_id
                    merged[(spin_id, sku_id)] = item_obj

        for entry in desired_items:
            spin_id = str(entry["spinId"])
            sku_id = str(entry["skuId"]) if entry.get("skuId") is not None else None
            qty = max(1, _to_int(entry.get("quantity"), default=1))
            key = (spin_id, sku_id)
            item_obj = {"spinId": spin_id, "quantity": qty}
            if sku_id is not None:
                item_obj["skuId"] = sku_id
            merged[key] = item_obj

        args = self._build_args(
            "update_cart",
            {
                "selectedAddressId": resolved_addr,
                "items": list(merged.values()),
            },
        )
        raw_updated = await self.client.call_tool("update_cart", args)
        return normalize_cart_payload(raw_updated)

    async def search_products_ranked(
        self,
        raw_query: str,
        *,
        address_id: str | None = None,
        limit: int = 5,
    ) -> tuple[list[NormalizedProduct], ParsedQueryIntent, bool]:
        """Search products using normalized query terms and deterministic ranking."""
        intent = parse_query_intent(raw_query)
        raw_products = await self.search_products(intent.search_query, address_id=address_id)
        return filter_and_rank_products(raw_query, raw_products, limit=limit)

    async def search_products_multi(
        self,
        queries: list[str],
        *,
        address_id: str | None = None,
        max_concurrency: int = 3,
        limit_per_query: int = 5,
    ) -> dict[str, tuple[list[NormalizedProduct], ParsedQueryIntent, bool]]:
        """Execute independent read-only searches concurrently with bounded concurrency."""
        resolved_addr = await self.resolve_address_id(address_id)
        sem = asyncio.Semaphore(max(1, max_concurrency))
        unique_queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))

        async def _run_one(q: str) -> tuple[str, tuple[list[NormalizedProduct], ParsedQueryIntent, bool]]:
            async with sem:
                res = await self.search_products_ranked(q, address_id=resolved_addr, limit=limit_per_query)
                return q, res

        pairs = await asyncio.gather(*(_run_one(q) for q in unique_queries))
        return dict(pairs)

    async def revalidate_draft_cart(
        self,
        session_state: CommerceSessionState,
        new_address_id: str,
    ) -> dict[str, Any]:
        """Revalidate all draft items against a newly selected address."""
        if not session_state.draft_cart:
            return {"revalidated": [], "unavailable": []}

        queries = [item.name for item in session_state.draft_cart.values()]
        search_map = await self.search_products_multi(queries, address_id=new_address_id, max_concurrency=3)

        revalidated: list[str] = []
        unavailable: list[str] = []
        for ref_id, item in list(session_state.draft_cart.items()):
            ranked, _intent, _brand_ok = search_map.get(item.name, ([], parse_query_intent(item.name), False))
            in_stock_matches = [
                p
                for p in ranked
                if p.in_stock is not False
                and (
                    not item.quantity_or_size
                    or (p.quantity_or_size or "").lower() == item.quantity_or_size.lower()
                )
            ] or [p for p in ranked if p.in_stock is not False]

            if not in_stock_matches:
                item.needs_revalidation = True
                unavailable.append(item.name)
                continue

            best = in_stock_matches[0]
            new_refs = session_state.register_search_results(item.name, new_address_id, [best])
            best_ref = new_refs[0]
            item.address_id = new_address_id
            item.product_id = best_ref.product_id
            item.spin_id = best_ref.spin_id
            item.sku_id = best_ref.sku_id
            item.unit_price_inr = best_ref.effective_price_inr
            item.needs_revalidation = False
            revalidated.append(ref_id)

        return {"revalidated": revalidated, "unavailable": unavailable}

    async def sync_draft_to_provider(
        self,
        session_state: CommerceSessionState,
        *,
        preserve_existing: bool = True,
    ) -> NormalizedCartSummary:
        """Synchronize the local draft cart to Swiggy Instamart after explicit approval.

        Enforces write opt-in, exact proposal approval, address validity, concurrent
        external cart change detection, and idempotency.
        """
        if not self.client.allow_cart_mutations:
            raise ToolPermissionError(
                "Swiggy Instamart is in read-only mode (SWIGGY_MCP_ALLOW_CART_WRITE is false)."
            )

        selected_addr = session_state.require_selected_address()
        if not session_state.draft_cart:
            raise SyncApprovalError("Your draft order list is empty; add items before syncing.")

        if any(item.needs_revalidation for item in session_state.draft_cart.values()):
            raise SyncApprovalError(
                "Some draft items need revalidation at your selected delivery address before syncing."
            )

        if not session_state.is_sync_approved():
            raise SyncApprovalError(
                "Explicit user confirmation is required for the current draft cart before syncing to Instamart."
            )

        # Fetch latest live cart to detect concurrent edits made in the Swiggy app.
        live_cart = await self.get_cart(address_id=selected_addr.address_id)
        live_fp = compute_cart_fingerprint(live_cart)
        if live_fp != session_state.provider_cart_fingerprint:
            session_state.update_provider_cart(live_cart)
            session_state.sync_approval = None
            raise ConcurrentCartModificationError(
                "Your Swiggy Instamart cart changed outside Parayu since we last checked. "
                "Please review the updated cart and confirm again before syncing."
            )

        desired_items: list[dict[str, Any]] = []
        for item in session_state.draft_cart.values():
            if not item.spin_id:
                raise SyncApprovalError(f"Item '{item.name}' is missing a valid provider variant identifier.")
            entry: dict[str, Any] = {"spinId": item.spin_id, "quantity": item.quantity}
            if item.sku_id is not None:
                entry["skuId"] = item.sku_id
            desired_items.append(entry)

        # Idempotency guard: if live cart already contains all desired items at exact quantities, avoid duplicate write.
        live_by_pid = {ci.product_id: ci.quantity for ci in live_cart.items}
        if all(
            live_by_pid.get(item.product_id) == item.quantity
            for item in session_state.draft_cart.values()
        ) and (preserve_existing or len(live_cart.items) == len(session_state.draft_cart)):
            session_state.update_provider_cart(live_cart)
            session_state.cart_sync_state = "synced"
            session_state.sync_approval = None
            return live_cart

        updated = await self.prepare_cart(
            desired_items,
            address_id=selected_addr.address_id,
            preserve_existing=preserve_existing,
        )
        session_state.update_provider_cart(updated)
        session_state.cart_sync_state = "synced"
        session_state.sync_approval = None
        return updated


class MockCommerceProvider:
    """Adapter wrapping ``mock_store`` for ``COMMERCE_PROVIDER=mock`` mode."""

    def __init__(self) -> None:
        import mock_store

        self._store = mock_store

    async def get_addresses(self) -> list[NormalizedAddress]:
        return [
            NormalizedAddress(
                address_id="mock_home",
                label="Home",
                area_summary=self._store.USER_PROFILE["address"],
                is_default=True,
                serviceable=True,
            )
        ]

    async def search_products(self, query: str, *, address_id: str | None = None) -> list[NormalizedProduct]:
        matches = self._store._find_matching_items(query)  # noqa: SLF001
        return [
            NormalizedProduct(
                product_id=item["id"],
                name=item["name"],
                brand=None,
                quantity_or_size=item["unit"],
                price_inr=float(item["price_inr"]),
                discounted_price_inr=None,
                in_stock=bool(item.get("in_stock", True)),
                delivery_eta=f"{item.get('eta_mins', 12)} mins",
                spin_id=item["id"],
                sku_id=item["id"],
            )
            for item in matches
        ]

    async def get_cart(self, *, address_id: str | None = None) -> NormalizedCartSummary:
        return NormalizedCartSummary(selected_address_id=address_id or "mock_home")

    async def get_cart_summary(self, *, address_id: str | None = None) -> NormalizedCartSummary:
        return await self.get_cart(address_id=address_id)
