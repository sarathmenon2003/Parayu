"""Standalone CLI for validating the Swiggy Instamart MCP integration.

Defaults strictly to read-only operations. Cart modifications require
explicit opt-in (``--allow-cart-write``), and checkout/payment tools are
permanently blocked.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python scripts/test_instamart.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from integrations.swiggy.auth import (
    DEFAULT_REDIRECT_URI,
    SWIGGY_INSTAMART_MCP_URL,
    FileTokenStorage,
    authenticate_interactive,
    resolve_token_file,
)
from integrations.swiggy.client import SwiggyInstamartMCPClient
from integrations.swiggy.exceptions import SwiggyMCPError
from services.commerce import SwiggyInstamartProvider

load_dotenv()

DEFAULT_SEARCH_QUERIES = [
    "1 litre milk",
    "6 eggs",
    "brown bread",
    "1 kg rice",
    "bananas",
]


async def run_cli(args: argparse.Namespace) -> int:
    server_url = os.environ.get("SWIGGY_MCP_URL", SWIGGY_INSTAMART_MCP_URL).strip()
    redirect_uri = os.environ.get("SWIGGY_MCP_REDIRECT_URI", DEFAULT_REDIRECT_URI).strip()
    timeout_seconds = float(os.environ.get("SWIGGY_MCP_TIMEOUT_SECONDS", "30"))

    if args.login:
        auth_summary = await authenticate_interactive(
            session_key=args.session,
            server_url=server_url,
            redirect_uri=redirect_uri,
            timeout_seconds=args.auth_timeout,
            open_browser=args.open_browser,
        )
        print(json.dumps({"auth": auth_summary}, indent=2))
        if not (args.discover or args.addresses or args.search or args.cart or args.all_readonly):
            return 0

    storage = FileTokenStorage(resolve_token_file(args.session))
    if args.status:
        print(json.dumps({"token_status": storage.get_redacted_status()}, indent=2))
        return 0

    client = SwiggyInstamartMCPClient(
        server_url=server_url,
        session_key=args.session,
        redirect_uri=redirect_uri,
        timeout_seconds=timeout_seconds,
        allow_cart_mutations=bool(args.allow_cart_write),
    )

    try:
        async with SwiggyInstamartProvider(client) as provider:
            output: dict[str, Any] = {"mode": "cart_write" if args.allow_cart_write else "read_only"}

            if args.discover or args.all_readonly:
                tools = await provider.discover_tools()
                output["discovered_tools"] = [asdict(t) for t in tools]

            if args.addresses or args.all_readonly:
                addresses = await provider.get_addresses()
                output["addresses_redacted"] = [asdict(a) for a in addresses]

            if args.search or args.all_readonly:
                queries = args.search if args.search else DEFAULT_SEARCH_QUERIES
                search_results: dict[str, Any] = {}
                for query in queries:
                    products = await provider.search_products(query, address_id=args.address_id)
                    search_results[query] = [
                        {
                            "product_id": p.product_id,
                            "name": p.name,
                            "brand": p.brand,
                            "quantity_or_size": p.quantity_or_size,
                            "price_inr": p.price_inr,
                            "discounted_price_inr": p.discounted_price_inr,
                            "in_stock": p.in_stock,
                            "delivery_eta": p.delivery_eta,
                            "spin_id": p.spin_id,
                            "sku_id": p.sku_id,
                        }
                        for p in products[:5]
                    ]
                output["search_results"] = search_results

            if args.cart or args.all_readonly:
                cart = await provider.get_cart(address_id=args.address_id)
                output["cart"] = {
                    "items": [asdict(item) for item in cart.items],
                    "subtotal_inr": cart.subtotal_inr,
                    "delivery_fee_inr": cart.delivery_fee_inr,
                    "handling_fee_inr": cart.handling_fee_inr,
                    "discount_inr": cart.discount_inr,
                    "extra_charges_inr": cart.extra_charges_inr,
                    "total_payable_inr": cart.total_payable_inr,
                    "estimated_delivery_time": cart.estimated_delivery_time,
                    "selected_address_id": cart.selected_address_id,
                }

            print(json.dumps(output, indent=2, ensure_ascii=False))
            return 0
    except SwiggyMCPError as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, indent=2))
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate Swiggy Instamart MCP (read-only by default)")
    parser.add_argument("--session", default="default", help="Isolated local OAuth session key")
    parser.add_argument("--status", action="store_true", help="Show redacted local OAuth token status")
    parser.add_argument("--login", action="store_true", help="Run interactive browser OAuth PKCE flow")
    parser.add_argument("--open-browser", action="store_true", help="Open browser automatically during --login")
    parser.add_argument("--auth-timeout", type=float, default=300.0, help="OAuth callback timeout in seconds")
    parser.add_argument("--discover", action="store_true", help="Discover available Instamart MCP tools")
    parser.add_argument("--addresses", action="store_true", help="Fetch redacted saved delivery addresses")
    parser.add_argument("--search", action="append", help="Search query (can be repeated)")
    parser.add_argument("--cart", action="store_true", help="Inspect current Instamart cart (read-only)")
    parser.add_argument("--all-readonly", action="store_true", help="Run all safe read-only checks")
    parser.add_argument("--address-id", default=None, help="Explicit address ID to pass to search/cart")
    parser.add_argument(
        "--allow-cart-write",
        action="store_true",
        help="Explicit opt-in required to allow cart modifications (disabled by default)",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not any(
        [args.status, args.login, args.discover, args.addresses, args.search, args.cart, args.all_readonly]
    ):
        args.all_readonly = True
    return asyncio.run(run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
