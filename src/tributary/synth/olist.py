"""Optional: build a clean company from the Olist e-commerce CSVs.

Olist needs a Kaggle login, so Tributary never downloads it. If you place the CSVs in
`data/olist/`, `trib synth from-olist` turns them into the same clean-company tables the
synthetic generator produces (customers get seeded fake names/emails/phones because Olist
is anonymised), and the dirtifier then splits them into the usual three sources.
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from tributary.reference import IE_TOWNS, PERSON_FIRST_NAMES, PERSON_LAST_NAMES
from tributary.synth.company import CompanyGenerator, make_eircode, make_ie_phone

REQUIRED = [
    "olist_customers_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_products_dataset.csv",
]


def olist_available(directory: Path | str) -> bool:
    d = Path(directory)
    return all((d / name).exists() for name in REQUIRED)


def olist_to_company(
    directory: Path | str, seed: int = 7, max_customers: int = 5000
) -> dict[str, pd.DataFrame]:
    d = Path(directory)
    rng = random.Random(seed)
    gen = CompanyGenerator(seed=seed, n_customers=0)
    cust = pd.read_csv(d / REQUIRED[0], dtype=str)
    unique_ids = sorted(cust["customer_unique_id"].unique())[:max_customers]
    keep = set(unique_ids)
    id_map = dict(zip(cust["customer_id"], cust["customer_unique_id"], strict=False))

    customers = []
    for i, uid in enumerate(unique_ids, 1):
        first, last = rng.choice(PERSON_FIRST_NAMES), rng.choice(PERSON_LAST_NAMES)
        town, county, routing = rng.choice(IE_TOWNS)
        customers.append(
            {
                "customer_id": f"C-{i:06d}",
                "olist_uid": uid,
                "customer_type": "person",
                "first_name": first,
                "last_name": last,
                "full_name": f"{first} {last}",
                "company_name": None,
                "trading_name": None,
                "email": gen._email(first, last),
                "phone": make_ie_phone(rng),
                "address_line1": f"{rng.randint(1, 200)} Main Street",
                "town": town,
                "county": county,
                "postcode": make_eircode(rng, routing),
                "country": "IE",
                "created_at": "2017-01-01",
                "moved_at": None,
                "prev_email": None,
                "prev_phone": None,
                "prev_address_line1": None,
                "prev_town": None,
                "prev_county": None,
                "prev_postcode": None,
            }
        )
    customers_df = pd.DataFrame(customers)
    uid_to_cid = dict(zip(customers_df["olist_uid"], customers_df["customer_id"], strict=False))

    orders = pd.read_csv(d / REQUIRED[1], dtype=str)
    orders["uid"] = orders["customer_id"].map(id_map)
    orders = orders[orders["uid"].isin(keep)]
    orders_df = pd.DataFrame(
        {
            "order_id": orders["order_id"].str[:10].radd("SO-"),
            "customer_id": orders["uid"].map(uid_to_cid),
            "order_date": orders["order_purchase_timestamp"].str[:10],
            "status": orders["order_status"].replace(
                {"delivered": "completed", "canceled": "cancelled"}
            ),
            "_olist_order": orders["order_id"],
        }
    )
    oid_map = dict(zip(orders_df["_olist_order"], orders_df["order_id"], strict=False))
    items = pd.read_csv(d / REQUIRED[2], dtype=str)
    items = items[items["order_id"].isin(oid_map)]
    items_df = pd.DataFrame(
        {
            "order_id": items["order_id"].map(oid_map),
            "line_no": items["order_item_id"].astype(int),
            "sku": items["product_id"].str[:8].radd("SKU-"),
            "product_name": items["product_id"].str[:6].radd("Product "),
            "quantity": 1,
            "unit_price": items["price"].astype(float).round(2),
        }
    )
    items_df["line_total"] = items_df["unit_price"]
    pays = pd.read_csv(d / REQUIRED[3], dtype=str)
    pays = pays[pays["order_id"].isin(oid_map)].drop_duplicates("order_id")
    order_cust = dict(zip(orders_df["order_id"], orders_df["customer_id"], strict=False))
    order_date = dict(zip(orders_df["order_id"], orders_df["order_date"], strict=False))
    payments_df = pd.DataFrame(
        {
            "payment_id": [f"PAY-{i:06d}" for i in range(1, len(pays) + 1)],
            "order_id": pays["order_id"].map(oid_map).values,
            "payment_date": [order_date[oid_map[o]] for o in pays["order_id"]],
            "amount": pays["payment_value"].astype(float).round(2).values,
            "method": pays["payment_type"]
            .replace({"credit_card": "card", "boleto": "bank_transfer"})
            .values,
        }
    )
    payments_df["customer_id"] = payments_df["order_id"].map(order_cust)
    payments_df["amount_gross"] = (payments_df["amount"] * 1.23).round(2)
    return {
        "suppliers": pd.DataFrame(columns=["supplier_id"]),
        "products": pd.DataFrame(columns=["sku"]),
        "customers": customers_df,
        "contacts": pd.DataFrame(columns=["contact_id", "customer_id", "name", "role", "phone"]),
        "orders": orders_df.drop(columns="_olist_order"),
        "order_items": items_df,
        "payments": payments_df,
    }
