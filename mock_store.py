"""In-memory mock grocery & OTC wellness store with LiveKit Agent function tools.

All orders are strictly simulated and logged locally to ``mock_orders.json``.
No real payments, checkouts, or external API calls are ever performed.
"""

from __future__ import annotations

import json
import random
import string
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from livekit.agents import llm

MOCK_ORDERS_FILE = Path(__file__).resolve().parent / "mock_orders.json"

USER_PROFILE: dict[str, Any] = {
    "name": "Meera Ji",
    "address": "Flat 402, Shanti Niketan Apartments, Indiranagar, Bengaluru 560038",
    "default_payment_mode": "Cash on Delivery",
}

CATALOG: list[dict[str, Any]] = [
    # --- Vegetables ---
    {
        "id": "onions_1kg",
        "name": "Fresh Red Onions",
        "unit": "1 kg",
        "category": "vegetables",
        "price_inr": 42,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["onion", "onions", "pyaaz", "pyaz", "kanda", "ulli", "vengayam", "ഉള്ളി", "സവാള", "प्याज", "प्याज़", "vegetable", "vegetables", "sabzi"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Fresh Red Onions (1 kg)", "price_inr": 42, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Nashik Red Onions (2 kg)", "price_inr": 78, "eta_mins": 22},
        ],
    },
    {
        "id": "potatoes_1kg",
        "name": "Fresh Potatoes",
        "unit": "1 kg",
        "category": "vegetables",
        "price_inr": 36,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["potato", "potatoes", "aloo", "alu", "batata", "urulaikizhangu", "ഉരുളക്കിഴങ്ങ്", "आलू", "vegetable", "vegetables", "sabzi"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Fresh Potatoes (1 kg)", "price_inr": 36, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Farm Potatoes (2 kg)", "price_inr": 66, "eta_mins": 22},
        ],
    },
    {
        "id": "tomatoes_1kg",
        "name": "Desi Red Tomatoes",
        "unit": "1 kg",
        "category": "vegetables",
        "price_inr": 48,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["tomato", "tomatoes", "tamatar", "thakkali", "തക്കാളി", "टमाटर", "vegetable", "vegetables", "sabzi"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Desi Red Tomatoes (1 kg)", "price_inr": 48, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Hybrid Tomatoes (1 kg)", "price_inr": 42, "eta_mins": 20},
        ],
    },
    {
        "id": "carrots_500g",
        "name": "Fresh Ooty Carrots",
        "unit": "500 g",
        "category": "vegetables",
        "price_inr": 38,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["carrot", "carrots", "gajar", "vegetable", "vegetables", "sabzi"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Fresh Ooty Carrots (500 g)", "price_inr": 38, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Fresh Carrots (1 kg)", "price_inr": 68, "eta_mins": 22},
        ],
    },
    {
        "id": "ginger_garlic_combo",
        "name": "Fresh Ginger & Garlic Combo",
        "unit": "250 g each",
        "category": "vegetables",
        "price_inr": 75,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["ginger", "garlic", "adrak", "lahsun", "inji", "poondu", "vegetable", "vegetables", "sabzi"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Ginger 250g + Garlic 250g", "price_inr": 75, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Ginger 250g + Garlic 250g", "price_inr": 69, "eta_mins": 22},
        ],
    },
    {
        "id": "coriander_chillies",
        "name": "Fresh Coriander & Green Chillies",
        "unit": "1 bunch + 100 g",
        "category": "vegetables",
        "price_inr": 25,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["coriander", "dhaniya", "chilli", "chillies", "green chilli", "mirchi", "hari mirch", "vegetable", "sabzi"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Coriander Bunch + 100g Chillies", "price_inr": 25, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Coriander Bunch + 200g Chillies", "price_inr": 32, "eta_mins": 20},
        ],
    },
    # --- Fruits ---
    {
        "id": "bananas_pack",
        "name": "Fresh Robusta Bananas",
        "unit": "1 pack (6 pcs)",
        "category": "fruits",
        "price_inr": 45,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["banana", "bananas", "kela", "kele", "pazham", "fruit", "fruits"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Fresh Robusta Bananas (6 pcs)", "price_inr": 45, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Yelakki Small Bananas (1 kg)", "price_inr": 78, "eta_mins": 20},
        ],
    },
    {
        "id": "apples_1kg",
        "name": "Shimla Red Apples",
        "unit": "1 kg (5-6 pcs)",
        "category": "fruits",
        "price_inr": 180,
        "in_stock": True,
        "eta_mins": 14,
        "aliases": ["apple", "apples", "seb", "sev", "fruit", "fruits"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Shimla Red Apples (1 kg)", "price_inr": 180, "eta_mins": 14},
            {"platform": "BazaarMart Value", "pack": "Kashmiri Apples (1 kg)", "price_inr": 165, "eta_mins": 25},
        ],
    },
    {
        "id": "oranges_1kg",
        "name": "Nagpur Sweet Oranges",
        "unit": "1 kg",
        "category": "fruits",
        "price_inr": 110,
        "in_stock": True,
        "eta_mins": 14,
        "aliases": ["orange", "oranges", "santra", "mosambi", "fruit", "fruits"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Nagpur Sweet Oranges (1 kg)", "price_inr": 110, "eta_mins": 14},
            {"platform": "BazaarMart Value", "pack": "Imported Valencia Oranges (1 kg)", "price_inr": 145, "eta_mins": 24},
        ],
    },
    {
        "id": "pomegranate_1kg",
        "name": "Fresh Pomegranate",
        "unit": "1 kg (3-4 pcs)",
        "category": "fruits",
        "price_inr": 195,
        "in_stock": True,
        "eta_mins": 14,
        "aliases": ["pomegranate", "pomegranates", "anar", "anaar", "fruit", "fruits"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Fresh Pomegranate (1 kg)", "price_inr": 195, "eta_mins": 14},
            {"platform": "BazaarMart Value", "pack": "Fresh Pomegranate (500 g)", "price_inr": 102, "eta_mins": 22},
        ],
    },
    # --- Dairy & Eggs ---
    {
        "id": "milk_toned_500ml",
        "name": "Amul Taaza Toned Milk",
        "unit": "500 ml",
        "category": "dairy",
        "price_inr": 28,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["milk", "doodh", "dudh", "paal", "പാല്", "പാൽ", "दूध", "amul", "toned milk", "half litre milk", "500ml milk", "dairy"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Amul Taaza Toned Milk (500 ml)", "price_inr": 28, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Nandini Toned Milk (500 ml)", "price_inr": 26, "eta_mins": 20},
        ],
    },
    {
        "id": "milk_toned_1l",
        "name": "Amul Taaza Toned Milk",
        "unit": "1 litre",
        "category": "dairy",
        "price_inr": 56,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["milk", "doodh", "dudh", "paal", "പാല്", "പാൽ", "दूध", "amul", "toned milk", "1 litre milk", "dairy"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Amul Taaza Toned Milk (1 litre)", "price_inr": 56, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Mother Dairy Toned Milk (2 litres)", "price_inr": 108, "eta_mins": 22},
        ],
    },
    {
        "id": "milk_fullcream_1l",
        "name": "Amul Gold Full Cream Milk",
        "unit": "1 litre",
        "category": "dairy",
        "price_inr": 68,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["full cream milk", "amul gold", "gold milk", "milk", "doodh", "paal", "പാല്", "പാൽ", "दूध", "dairy"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Amul Gold Full Cream Milk (1 litre)", "price_inr": 68, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Mother Dairy Full Cream Milk (1 litre)", "price_inr": 66, "eta_mins": 22},
        ],
    },
    {
        "id": "eggs_6",
        "name": "Farm Fresh White Eggs",
        "unit": "6 pieces",
        "category": "dairy",
        "price_inr": 50,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["6 eggs", "half dozen eggs", "eggs", "egg", "anda", "ande", "mutta", "മുട്ട", "अंडा", "अंडे"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Farm Fresh White Eggs (6 pieces)", "price_inr": 50, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Farm Fresh White Eggs (6 pieces)", "price_inr": 48, "eta_mins": 20},
        ],
    },
    {
        "id": "eggs_12",
        "name": "Farm Fresh White Eggs",
        "unit": "12 pieces",
        "category": "dairy",
        "price_inr": 96,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["12 eggs", "dozen eggs", "eggs", "egg", "anda", "ande", "mutta", "മുട്ട", "अंडा", "अंडे"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Farm Fresh White Eggs (12 pieces)", "price_inr": 96, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Country Brown Eggs (12 pieces)", "price_inr": 115, "eta_mins": 20},
        ],
    },
    {
        "id": "eggs_brown_6",
        "name": "Country Brown Eggs",
        "unit": "6 pieces",
        "category": "dairy",
        "price_inr": 62,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["brown eggs", "nadan mutta", "country eggs", "eggs", "mutta", "മുട്ട"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Country Brown Eggs (6 pieces)", "price_inr": 62, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Country Brown Eggs (12 pieces)", "price_inr": 115, "eta_mins": 20},
        ],
    },
    {
        "id": "curd_500g",
        "name": "Amul Masti Fresh Curd",
        "unit": "500 g pouch",
        "category": "dairy",
        "price_inr": 42,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["curd", "dahi", "yogurt", "yoghurt", "thayir", "dairy"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Amul Masti Fresh Curd (500 g)", "price_inr": 42, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Nandini Curd (1 kg)", "price_inr": 76, "eta_mins": 20},
        ],
    },
    {
        "id": "paneer_200g",
        "name": "Fresh Malai Paneer",
        "unit": "200 g pack",
        "category": "dairy",
        "price_inr": 92,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["paneer", "cottage cheese", "malai paneer", "dairy"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Amul Malai Paneer (200 g)", "price_inr": 92, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Milky Mist Paneer (200 g)", "price_inr": 88, "eta_mins": 22},
        ],
    },
    {
        "id": "butter_100g",
        "name": "Amul Salted Butter",
        "unit": "100 g pack",
        "category": "dairy",
        "price_inr": 60,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["butter", "makkhan", "amul butter", "dairy"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Amul Salted Butter (100 g)", "price_inr": 60, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Amul Salted Butter (500 g)", "price_inr": 285, "eta_mins": 22},
        ],
    },
    # --- Bakery & Snacks ---
    {
        "id": "bread_white_400g",
        "name": "Britannia Daily Fresh White Bread",
        "unit": "400 g loaf",
        "category": "bakery",
        "price_inr": 45,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["white bread", "milk bread", "bread", "pav", "double roti", "ബ്രെഡ്", "റൊട്ടി", "ब्रेड", "bakery"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Britannia White Bread (400 g)", "price_inr": 45, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Modern White Bread (400 g)", "price_inr": 42, "eta_mins": 22},
        ],
    },
    {
        "id": "bread_wheat",
        "name": "Britannia 100% Whole Wheat Bread",
        "unit": "400 g loaf",
        "category": "bakery",
        "price_inr": 50,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["wheat bread", "whole wheat bread", "brown bread", "atta bread", "bread", "ബ്രെഡ്", "ഗോതമ്പ് ബ്രെഡ്", "ब्रेड", "bakery"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Britannia Whole Wheat Bread (400 g)", "price_inr": 50, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Harvest Gold Atta Bread (450 g)", "price_inr": 48, "eta_mins": 24},
        ],
    },
    {
        "id": "bread_multigrain_400g",
        "name": "Harvest Gold Multigrain Bread",
        "unit": "400 g loaf",
        "category": "bakery",
        "price_inr": 62,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["multigrain bread", "multi grain bread", "seed bread", "bread", "ബ്രെഡ്", "ब्रेड", "bakery"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Harvest Gold Multigrain Bread (400 g)", "price_inr": 62, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "The Health Factory Multigrain Bread (400 g)", "price_inr": 68, "eta_mins": 22},
        ],
    },
    {
        "id": "biscuits_marie",
        "name": "Britannia Marie Gold Biscuits",
        "unit": "250 g pack",
        "category": "bakery",
        "price_inr": 40,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["biscuit", "biscuits", "marie", "marie gold", "digestive", "snacks", "chai biscuit"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Britannia Marie Gold (250 g)", "price_inr": 40, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "McVitie's Digestive Biscuits (400 g)", "price_inr": 85, "eta_mins": 22},
        ],
    },
    # --- Staples & Cooking ---
    {
        "id": "rice_basmati_1kg",
        "name": "India Gate Basmati Rice",
        "unit": "1 kg",
        "category": "staples",
        "price_inr": 145,
        "in_stock": True,
        "eta_mins": 15,
        "aliases": ["basmati rice", "basmati", "rice", "chawal", "ari", "അരി", "चावल", "staples"],
        "options": [
            {"platform": "QuickKart Express", "pack": "India Gate Basmati Rice (1 kg)", "price_inr": 145, "eta_mins": 15},
            {"platform": "BazaarMart Value", "pack": "India Gate Basmati Rice (5 kg)", "price_inr": 640, "eta_mins": 25},
        ],
    },
    {
        "id": "rice_matta_5kg",
        "name": "Pavizham Kerala Matta Rice",
        "unit": "5 kg",
        "category": "staples",
        "price_inr": 340,
        "in_stock": True,
        "eta_mins": 15,
        "aliases": ["matta rice", "kerala rice", "red rice", "kuthari", "മട്ട അരി", "അരി", "rice", "staples"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Pavizham Kerala Matta Rice (5 kg)", "price_inr": 340, "eta_mins": 15},
            {"platform": "BazaarMart Value", "pack": "Nirapara Matta Rice (5 kg)", "price_inr": 330, "eta_mins": 25},
        ],
    },
    {
        "id": "rice_sona_5kg",
        "name": "Sona Masoori Raw Rice",
        "unit": "5 kg",
        "category": "staples",
        "price_inr": 310,
        "in_stock": True,
        "eta_mins": 15,
        "aliases": ["sona masoori", "white rice", "raw rice", "rice", "chawal", "അരി", "चावल", "staples"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Sona Masoori Raw Rice (5 kg)", "price_inr": 310, "eta_mins": 15},
            {"platform": "BazaarMart Value", "pack": "Daawat Sona Masoori (5 kg)", "price_inr": 298, "eta_mins": 25},
        ],
    },
    {
        "id": "atta_5kg",
        "name": "Aashirvaad Shudh Chakki Atta",
        "unit": "5 kg bag",
        "category": "staples",
        "price_inr": 245,
        "in_stock": True,
        "eta_mins": 15,
        "aliases": ["atta", "aata", "flour", "wheat flour", "gehun", "staples"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Aashirvaad Shudh Chakki Atta (5 kg)", "price_inr": 245, "eta_mins": 15},
            {"platform": "BazaarMart Value", "pack": "Fortune Chakki Fresh Atta (5 kg)", "price_inr": 229, "eta_mins": 25},
        ],
    },
    {
        "id": "dal_toor_1kg",
        "name": "Tata Sampann Toor Dal",
        "unit": "1 kg pack",
        "category": "staples",
        "price_inr": 165,
        "in_stock": True,
        "eta_mins": 14,
        "aliases": ["dal", "daal", "toor dal", "arhar", "lentils", "parippu", "staples"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Tata Sampann Unpolished Toor Dal (1 kg)", "price_inr": 165, "eta_mins": 14},
            {"platform": "BazaarMart Value", "pack": "Organic Toor Dal (1 kg)", "price_inr": 155, "eta_mins": 24},
        ],
    },
    {
        "id": "oil_sunflower_1l",
        "name": "Fortune Sunlite Sunflower Oil",
        "unit": "1 litre",
        "category": "staples",
        "price_inr": 148,
        "in_stock": True,
        "eta_mins": 14,
        "aliases": ["sunflower oil", "cooking oil", "oil", "tel", "enna", "എണ്ണ", "तेल", "staples"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Fortune Sunflower Oil (1 litre)", "price_inr": 148, "eta_mins": 14},
            {"platform": "BazaarMart Value", "pack": "Saffola Gold Oil (1 litre)", "price_inr": 175, "eta_mins": 22},
        ],
    },
    {
        "id": "oil_coconut_1l",
        "name": "KPL Shudhi Pure Coconut Oil",
        "unit": "1 litre",
        "category": "staples",
        "price_inr": 240,
        "in_stock": True,
        "eta_mins": 14,
        "aliases": ["coconut oil", "velichenna", "വെളിച്ചെണ്ണ", "nariyal tel", "oil", "staples"],
        "options": [
            {"platform": "QuickKart Express", "pack": "KPL Shudhi Coconut Oil (1 litre)", "price_inr": 240, "eta_mins": 14},
            {"platform": "BazaarMart Value", "pack": "Parachute 100% Pure Coconut Oil (1 litre)", "price_inr": 255, "eta_mins": 22},
        ],
    },
    {
        "id": "sugar_1kg",
        "name": "Madhur Pure Refined Sugar",
        "unit": "1 kg pack",
        "category": "staples",
        "price_inr": 54,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["sugar", "cheeni", "chini", "shakkar", "panchasara", "staples"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Madhur Pure Sugar (1 kg)", "price_inr": 54, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Organic Brown Sugar (1 kg)", "price_inr": 95, "eta_mins": 22},
        ],
    },
    {
        "id": "salt_1kg",
        "name": "Tata Iodised Salt",
        "unit": "1 kg pack",
        "category": "staples",
        "price_inr": 28,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["salt", "namak", "uppu", "tata salt", "staples"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Tata Iodised Salt (1 kg)", "price_inr": 28, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Tata Rock Salt Sendha Namak (1 kg)", "price_inr": 110, "eta_mins": 20},
        ],
    },
    {
        "id": "tea_250g",
        "name": "Brooke Bond Red Label Tea",
        "unit": "250 g pack",
        "category": "beverages",
        "price_inr": 140,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["tea", "chai", "chai patti", "chaya", "tea powder", "beverages"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Red Label Tea (250 g)", "price_inr": 140, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Tata Tea Gold (500 g)", "price_inr": 295, "eta_mins": 22},
        ],
    },
    {
        "id": "coffee_200g",
        "name": "Bru Instant Coffee",
        "unit": "200 g jar",
        "category": "beverages",
        "price_inr": 260,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["coffee", "kapi", "kaapi", "bru", "nescafe", "filter coffee", "beverages"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Bru Instant Coffee (200 g)", "price_inr": 260, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Nescafe Classic Coffee (100 g)", "price_inr": 310, "eta_mins": 20},
        ],
    },
    # --- Household & OTC Wellness ---
    {
        "id": "soap_pack",
        "name": "Dettol Original Bath Soap",
        "unit": "pack of 4",
        "category": "household",
        "price_inr": 145,
        "in_stock": True,
        "eta_mins": 14,
        "aliases": ["soap", "sabun", "bath soap", "dettol", "household"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Dettol Bath Soap (pack of 4)", "price_inr": 145, "eta_mins": 14},
            {"platform": "BazaarMart Value", "pack": "Dove Cream Beauty Bar (pack of 3)", "price_inr": 168, "eta_mins": 22},
        ],
    },
    {
        "id": "dishwash_500ml",
        "name": "Vim Lemon Dishwash Gel",
        "unit": "500 ml bottle",
        "category": "household",
        "price_inr": 115,
        "in_stock": True,
        "eta_mins": 14,
        "aliases": ["dishwash", "vim", "bartan", "detergent", "cleaning", "household"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Vim Lemon Dishwash Gel (500 ml)", "price_inr": 115, "eta_mins": 14},
            {"platform": "BazaarMart Value", "pack": "Pril Lime Dishwash Liquid (750 ml)", "price_inr": 158, "eta_mins": 22},
        ],
    },
    {
        "id": "otc_paracetamol",
        "name": "Paracetamol 500mg Tablets (OTC)",
        "unit": "strip of 15 tablets",
        "category": "otc_wellness",
        "price_inr": 34,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["paracetamol", "crocin", "dolo", "fever", "headache", "bukhar", "dard", "otc"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Paracetamol 500mg OTC (15 tablets)", "price_inr": 34, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "Paracetamol 500mg OTC (2 strips, 30 tablets)", "price_inr": 62, "eta_mins": 20},
        ],
    },
    {
        "id": "otc_ors",
        "name": "Electral ORS Hydration Powder (OTC)",
        "unit": "pack of 5 sachets",
        "category": "otc_wellness",
        "price_inr": 110,
        "in_stock": True,
        "eta_mins": 12,
        "aliases": ["ors", "electral", "hydration", "dehydration", "electrolyte", "weakness", "otc"],
        "options": [
            {"platform": "QuickKart Express", "pack": "Electral ORS Powder (5 sachets)", "price_inr": 110, "eta_mins": 12},
            {"platform": "BazaarMart Value", "pack": "ORSL Ready-to-Drink Apple (4 x 200ml)", "price_inr": 140, "eta_mins": 18},
        ],
    },
]

USUAL_ORDER: list[dict[str, Any]] = [
    {"item_id": "milk_toned_1l", "name": "Amul Taaza Toned Milk (1 litre)", "quantity": 2, "unit_price_inr": 56},
    {"item_id": "eggs_12", "name": "Farm Fresh White Eggs (12 pieces)", "quantity": 1, "unit_price_inr": 96},
    {"item_id": "bananas_pack", "name": "Fresh Robusta Bananas (6 pieces)", "quantity": 1, "unit_price_inr": 45},
]

CATALOG_BY_ID: dict[str, dict[str, Any]] = {item["id"]: item for item in CATALOG}


def find_item(item_id_or_name: str) -> dict[str, Any] | None:
    """Resolve an exact catalog ID or best-matching item name."""
    key = item_id_or_name.strip()
    if key in CATALOG_BY_ID:
        return CATALOG_BY_ID[key]
    low = key.lower()
    for item in CATALOG:
        if item["id"].lower() == low or item["name"].lower() == low:
            return item
    matches = _find_matching_items(low)
    return matches[0] if matches else None


def _find_matching_items(query: str) -> list[dict[str, Any]]:
    normalized = query.strip().lower()
    if not normalized:
        return CATALOG

    tokens = [tok for tok in normalized.replace(",", " ").split() if tok]
    matches: list[dict[str, Any]] = []
    for item in CATALOG:
        haystack = " ".join(
            [item["name"].lower(), item["category"].lower(), item["unit"].lower(), *item["aliases"]]
        )
        if normalized in haystack or any(tok in haystack for tok in tokens):
            matches.append(item)
    return matches


def _generate_mock_order_id() -> str:
    suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
    return f"MOCK-{suffix}"


def _append_order_log(order_record: dict[str, Any]) -> None:
    existing: list[dict[str, Any]] = []
    if MOCK_ORDERS_FILE.exists():
        try:
            data = json.loads(MOCK_ORDERS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                existing = data
        except json.JSONDecodeError:
            existing = []
    existing.append(order_record)
    MOCK_ORDERS_FILE.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")


@llm.function_tool(
    description="Get the user's saved weekly 'usual' grocery order with itemized INR prices, total, saved address, and delivery ETA."
)
async def get_usual_order() -> str:
    """Return the user's saved weekly order and prices."""
    lines: list[str] = []
    total = 0
    for entry in USUAL_ORDER:
        subtotal = entry["quantity"] * entry["unit_price_inr"]
        total += subtotal
        lines.append(f"{entry['quantity']} x {entry['name']} = Rs. {subtotal}")

    return json.dumps(
        {
            "customer_name": USER_PROFILE["name"],
            "address": USER_PROFILE["address"],
            "default_payment_mode": USER_PROFILE["default_payment_mode"],
            "items": lines,
            "total_inr": total,
            "eta_mins": 12,
        },
        ensure_ascii=False,
    )


@llm.function_tool(
    description=(
        "List available in-stock items in the mock store, optionally filtered by category "
        "(vegetables, fruits, dairy, bakery, staples, beverages, household, otc_wellness)."
    )
)
async def list_available_items(category: str = "") -> str:
    """Return available in-stock items, optionally filtered by category."""
    cat = category.strip().lower()
    items = [item for item in CATALOG if not cat or item["category"] == cat]
    if not items:
        categories = sorted({item["category"] for item in CATALOG})
        return json.dumps(
            {
                "found": False,
                "available_categories": categories,
                "message": "Category not found. Use one of the available categories.",
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "found": True,
            "category": cat or "all",
            "items": [
                {
                    "id": item["id"],
                    "name": item["name"],
                    "unit": item["unit"],
                    "price_inr": item["price_inr"],
                    "eta_mins": item["eta_mins"],
                }
                for item in items
            ],
        },
        ensure_ascii=False,
    )


@llm.function_tool(
    description="Search the mock grocery and OTC wellness catalog by item name, Hindi/English keyword, or category."
)
async def search_groceries(query: str) -> str:
    """Search matching grocery or OTC wellness items and return prices, stock status, and ETA."""
    matches = _find_matching_items(query)
    if not matches:
        categories = sorted({item["category"] for item in CATALOG})
        return json.dumps(
            {
                "query": query,
                "found": False,
                "message": "No matching items found in the mock store catalog.",
                "available_categories": categories,
                "hint": "Call list_available_items to see what is actually in stock before suggesting alternatives.",
            },
            ensure_ascii=False,
        )

    results = [
        {
            "id": item["id"],
            "name": item["name"],
            "unit": item["unit"],
            "price_inr": item["price_inr"],
            "in_stock": item["in_stock"],
            "eta_mins": item["eta_mins"],
            "category": item["category"],
        }
        for item in matches[:8]
    ]
    return json.dumps({"query": query, "found": True, "items": results}, ensure_ascii=False)


@llm.function_tool(
    description="Compare 2 mock platform or pack options for a grocery or OTC item by price in INR and delivery time."
)
async def compare_options(item_name: str) -> str:
    """Compare two mock platform/pack options for the given item by price and delivery time."""
    matches = _find_matching_items(item_name)
    if not matches:
        return json.dumps(
            {
                "item_name": item_name,
                "found": False,
                "message": "No comparison options found for that item.",
            },
            ensure_ascii=False,
        )

    item = matches[0]
    return json.dumps(
        {
            "item_name": item["name"],
            "found": True,
            "options": item["options"],
        },
        ensure_ascii=False,
    )


@llm.function_tool(
    description=(
        "Place a SIMULATED mock grocery order after the user has explicitly confirmed the items, "
        "total in INR, and payment mode. Logs locally to mock_orders.json without making any real order or charge."
    )
)
async def place_mock_order(
    items_summary: str,
    total_inr: int,
    payment_mode: str = "Cash on Delivery",
) -> str:
    """Log a simulated order to mock_orders.json and return a fake order ID and ETA."""
    order_id = _generate_mock_order_id()
    eta_mins = 12
    order_record = {
        "order_id": order_id,
        "simulated": True,
        "status": "MOCK_CONFIRMED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "customer_name": USER_PROFILE["name"],
        "delivery_address": USER_PROFILE["address"],
        "items_summary": items_summary,
        "total_inr": int(total_inr),
        "payment_mode": payment_mode,
        "eta_mins": eta_mins,
    }
    _append_order_log(order_record)

    return json.dumps(
        {
            "simulated": True,
            "order_id": order_id,
            "eta_mins": eta_mins,
            "total_inr": int(total_inr),
            "payment_mode": payment_mode,
            "delivery_address": USER_PROFILE["address"],
            "note": "Demo order logged locally to mock_orders.json. No real order or payment was made.",
        },
        ensure_ascii=False,
    )


MOCK_STORE_TOOLS = [
    get_usual_order,
    list_available_items,
    search_groceries,
    compare_options,
    place_mock_order,
]
