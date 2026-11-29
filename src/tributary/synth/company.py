"""Seeded generator for a clean, fictional Irish/UK company.

Produces suppliers, products, customers (with contact history for "moved" customers),
contacts, orders, order_items and payments. All values are already in canonical form
(E.164 phones, upper-case spaced postcodes, ISO dates), so they double as the ground
truth for golden-record evaluation.
"""

from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

import pandas as pd
from faker import Faker

from tributary.reference import (
    EMAIL_DOMAINS,
    IE_TOWNS,
    PERSON_FIRST_NAMES,
    PERSON_LAST_NAMES,
    STREET_NAMES,
    STREET_TYPES,
    TRADES,
    UK_TOWNS,
)

EIRCODE_CHARS = "ACDEFHKNPRTVWXY0123456789"
UK_INWARD_LETTERS = "ABDEFGHJLNPQRSTUWXYZ"
START = dt.date(2023, 1, 1)
END = dt.date(2025, 6, 30)
PRODUCT_CATEGORIES = ["Hardware", "Software", "Consumables", "Furniture", "Services", "Networking"]
PRODUCT_NOUNS = {
    "Hardware": ["Laptop", "Monitor", "Dock", "Keyboard", "Mouse", "Headset", "Webcam"],
    "Software": ["Licence", "Subscription", "Support Plan", "Backup Seat"],
    "Consumables": ["Toner", "Paper Ream", "Ink Cartridge", "Label Roll"],
    "Furniture": ["Desk", "Chair", "Cabinet", "Shelf"],
    "Services": ["Install Visit", "Training Day", "Audit"],
    "Networking": ["Router", "Switch", "Access Point", "Patch Cable"],
}
PRODUCT_ADJ = ["Pro", "Lite", "Max", "Plus", "Standard", "Compact", "Ultra", "Eco"]


def _ascii_local(text: str) -> str:
    import unicodedata

    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return "".join(ch for ch in folded.lower() if ch.isalnum())


def make_eircode(rng: random.Random, routing: str) -> str:
    return f"{routing} " + "".join(rng.choice(EIRCODE_CHARS) for _ in range(4))


def make_uk_postcode(rng: random.Random, outward: str) -> str:
    return f"{outward} {rng.randint(1, 9)}" + "".join(
        rng.choice(UK_INWARD_LETTERS) for _ in range(2)
    )


def make_ie_phone(rng: random.Random) -> str:
    if rng.random() < 0.7:  # mobile 08x
        return f"+3538{rng.choice('35679')}{rng.randint(1000000, 9999999)}"
    area = rng.choice(["1", "21", "91", "61", "51", "56"])
    digits = 7 if area == "1" else rng.choice([5, 7])
    return f"+353{area}" + "".join(str(rng.randint(0, 9)) for _ in range(digits))


def make_uk_phone(rng: random.Random) -> str:
    if rng.random() < 0.7:
        return f"+447{rng.randint(100000000, 999999999)}"
    return f"+4428{rng.randint(10000000, 99999999)}"


def random_date(rng: random.Random, start: dt.date = START, end: dt.date = END) -> dt.date:
    return start + dt.timedelta(days=rng.randint(0, (end - start).days))


def seasonal_date(rng: random.Random) -> dt.date:
    """Order dates with a Nov/Dec bump and a summer dip."""
    while True:
        d = random_date(rng)
        weight = {11: 1.6, 12: 1.9, 7: 0.7, 8: 0.7}.get(d.month, 1.0)
        if rng.random() < weight / 1.9:
            return d


class CompanyGenerator:
    def __init__(self, seed: int = 7, n_customers: int = 2000) -> None:
        self.rng = random.Random(seed)
        self.fake = Faker(["en_IE", "en_GB"])
        self.fake.seed_instance(seed)
        self.n_customers = n_customers
        self._emails: set[str] = set()

    # ------------------------------------------------------------- helpers
    def _address(self) -> dict[str, str]:
        rng = self.rng
        if rng.random() < 0.85:
            town, county, routing = rng.choice(IE_TOWNS)
            postcode, country = make_eircode(rng, routing), "IE"
        else:
            town, county, outward = rng.choice(UK_TOWNS)
            postcode, country = make_uk_postcode(rng, outward), "GB"
        line1 = f"{rng.randint(1, 220)} {rng.choice(STREET_NAMES)} {rng.choice(STREET_TYPES)}"
        if rng.random() < 0.15:
            line1 = f"Apartment {rng.randint(1, 60)}, " + line1
        return {
            "address_line1": line1,
            "town": town,
            "county": county,
            "postcode": postcode,
            "country": country,
        }

    def _email(self, first: str, last: str, domain: str | None = None) -> str:
        rng = self.rng
        fn, ln = _ascii_local(first), _ascii_local(last)
        pattern = rng.choice(["{f}.{l}", "{f}{l}", "{fi}{l}", "{f}_{l}", "{l}.{f}"])
        local = pattern.format(f=fn, l=ln, fi=fn[:1])
        domain = domain or rng.choice(EMAIL_DOMAINS)
        email = f"{local}@{domain}"
        n = 1
        while email in self._emails:
            n += 1
            email = f"{local}{rng.randint(1, 99) if n < 5 else n}@{domain}"
        self._emails.add(email)
        return email

    # ------------------------------------------------------------- tables
    def suppliers(self, n: int = 30) -> pd.DataFrame:
        rows = []
        for i in range(1, n + 1):
            name = f"{self.fake.last_name()} {self.rng.choice(TRADES)} {self.rng.choice(['Limited', 'DAC', 'PLC'])}"
            rows.append(
                {
                    "supplier_id": f"S-{i:03d}",
                    "name": name,
                    "country": self.rng.choice(["IE", "IE", "GB", "DE", "NL"]),
                    "email": f"orders@{_ascii_local(name.split()[0])}{i}.com",
                }
            )
        return pd.DataFrame(rows)

    def products(self, suppliers: pd.DataFrame, n: int = 200) -> pd.DataFrame:
        rows = []
        for i in range(1, n + 1):
            cat = self.rng.choice(PRODUCT_CATEGORIES)
            name = f"{self.rng.choice(PRODUCT_NOUNS[cat])} {self.rng.choice(PRODUCT_ADJ)} {self.rng.randint(10, 99)}"
            base = {
                "Hardware": 180,
                "Software": 90,
                "Consumables": 25,
                "Furniture": 240,
                "Services": 400,
                "Networking": 75,
            }[cat]
            price = round(base * self.rng.uniform(0.3, 2.5), 2)
            rows.append(
                {
                    "product_id": f"P-{i:04d}",
                    "sku": f"SKU-{10000 + i * 7}",
                    "name": name,
                    "category": cat,
                    "unit_price": price,
                    "supplier_id": self.rng.choice(suppliers["supplier_id"].tolist()),
                }
            )
        return pd.DataFrame(rows)

    def customers(self) -> pd.DataFrame:
        rng = self.rng
        rows = []
        for i in range(1, self.n_customers + 1):
            first, last = rng.choice(PERSON_FIRST_NAMES), rng.choice(PERSON_LAST_NAMES)
            is_business = rng.random() < 0.2
            company = trading = None
            if is_business:
                form = rng.choices(
                    ["Limited", "DAC", "PLC", "Unlimited Company", "Teoranta"],
                    weights=[75, 10, 3, 5, 7],
                )[0]
                base = rng.choice(
                    [
                        f"{_strip_prefix(last)} {rng.choice(TRADES)}",
                        f"{self.fake.last_name()} & {self.fake.last_name()} {rng.choice(TRADES)}",
                        f"{rng.choice(['Atlantic', 'Celtic', 'Liffey', 'Shannon', 'Emerald', 'Western', 'Harbour', 'Summit'])} {rng.choice(TRADES)}",
                    ]
                )
                company = f"{base} {form}"
                if rng.random() < 0.12:
                    trading = f"{_strip_prefix(last)}'s {rng.choice(TRADES)}"
            addr = self._address()
            phone = make_ie_phone(rng) if addr["country"] == "IE" else make_uk_phone(rng)
            domain = None
            if is_business and rng.random() < 0.7:
                domain = _ascii_local(company.split()[0]) + rng.choice([".ie", ".com", ".co.uk"])
            email = self._email(first, last, domain)
            created = random_date(rng, dt.date(2019, 1, 1), dt.date(2024, 6, 30))
            row = {
                "customer_id": f"C-{i:06d}",
                "customer_type": "business" if is_business else "person",
                "first_name": first,
                "last_name": last,
                "full_name": f"{first} {last}",
                "company_name": company,
                "trading_name": trading,
                "email": email,
                "phone": phone,
                **addr,
                "created_at": created.isoformat(),
                "moved_at": None,
                "prev_email": None,
                "prev_phone": None,
                "prev_address_line1": None,
                "prev_town": None,
                "prev_county": None,
                "prev_postcode": None,
            }
            if rng.random() < 0.15:  # customer moved / changed details
                moved = random_date(rng, max(created, dt.date(2023, 1, 1)), dt.date(2025, 3, 1))
                row["moved_at"] = moved.isoformat()
                old = self._address()
                row["prev_address_line1"] = old["address_line1"]
                row["prev_town"], row["prev_county"] = old["town"], old["county"]
                row["prev_postcode"] = old["postcode"]
                if rng.random() < 0.5:
                    row["prev_phone"] = (
                        make_ie_phone(rng) if addr["country"] == "IE" else make_uk_phone(rng)
                    )
                if rng.random() < 0.4:
                    row["prev_email"] = self._email(first, last)
            rows.append(row)
        return pd.DataFrame(rows)

    def contacts(self, customers: pd.DataFrame) -> pd.DataFrame:
        rows = []
        n = 0
        for c in customers[customers.customer_type == "business"].itertuples():
            people = [(c.full_name, "Owner" if self.rng.random() < 0.5 else "Director", c.phone)]
            if self.rng.random() < 0.4:
                other = (
                    f"{self.rng.choice(PERSON_FIRST_NAMES)} {self.rng.choice(PERSON_LAST_NAMES)}"
                )
                people.append(
                    (
                        other,
                        self.rng.choice(["Accounts", "Office Manager", "Buyer"]),
                        make_ie_phone(self.rng),
                    )
                )
            for name, role, phone in people:
                n += 1
                rows.append(
                    {
                        "contact_id": f"K-{n:05d}",
                        "customer_id": c.customer_id,
                        "name": name,
                        "role": role,
                        "phone": phone,
                    }
                )
        return pd.DataFrame(rows)

    def orders(
        self, customers: pd.DataFrame, products: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = self.rng
        orders, items = [], []
        order_no = 100000
        prod_rows = products.to_dict("records")
        for c in customers.itertuples():
            r = rng.random()
            if r < 0.28:
                n_orders = 0
            elif r < 0.97:
                n_orders = min(1 + int(rng.expovariate(0.6)), 12)  # repeat customers
            else:
                n_orders = rng.randint(15, 40)  # a few big accounts
            for _ in range(n_orders):
                order_no += 1
                d = seasonal_date(rng)
                status = rng.choices(["completed", "cancelled", "refunded"], weights=[90, 6, 4])[0]
                oid = f"SO-{order_no}"
                orders.append(
                    {
                        "order_id": oid,
                        "customer_id": c.customer_id,
                        "order_date": d.isoformat(),
                        "status": status,
                    }
                )
                for line in range(1, rng.choices([1, 2, 3, 4], weights=[45, 30, 15, 10])[0] + 1):
                    p = rng.choice(prod_rows)
                    qty = rng.choices([1, 2, 3, 5, 10], weights=[55, 20, 10, 10, 5])[0]
                    items.append(
                        {
                            "order_id": oid,
                            "line_no": line,
                            "sku": p["sku"],
                            "product_name": p["name"],
                            "quantity": qty,
                            "unit_price": p["unit_price"],
                            "line_total": round(qty * p["unit_price"], 2),
                        }
                    )
        return pd.DataFrame(orders), pd.DataFrame(items)

    def payments(self, orders: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
        rng = self.rng
        totals = items.groupby("order_id")["line_total"].sum().round(2).to_dict()
        rows = []
        n = 0
        for o in orders.itertuples():
            if o.status != "completed" or rng.random() < 0.05:
                continue
            n += 1
            pay_date = dt.date.fromisoformat(o.order_date) + dt.timedelta(days=rng.randint(0, 30))
            net = round(float(totals[o.order_id]), 2)
            rows.append(
                {
                    "payment_id": f"PAY-{n:06d}",
                    "order_id": o.order_id,
                    "customer_id": o.customer_id,
                    "payment_date": pay_date.isoformat(),
                    "amount": net,
                    "amount_gross": round(net * 1.23, 2),
                    "method": rng.choice(["card", "bank_transfer", "direct_debit"]),
                }
            )
        return pd.DataFrame(rows)

    def generate(self) -> dict[str, pd.DataFrame]:
        suppliers = self.suppliers()
        products = self.products(suppliers)
        customers = self.customers()
        contacts = self.contacts(customers)
        orders, items = self.orders(customers, products)
        payments = self.payments(orders, items)
        return {
            "suppliers": suppliers,
            "products": products,
            "customers": customers,
            "contacts": contacts,
            "orders": orders,
            "order_items": items,
            "payments": payments,
        }


def _strip_prefix(last: str) -> str:
    return last.replace("O'", "").replace("Ó ", "").replace("Mac ", "Mac").replace("Ní ", "")


def generate_company(seed: int = 7, n_customers: int = 2000) -> dict[str, pd.DataFrame]:
    return CompanyGenerator(seed=seed, n_customers=n_customers).generate()


def write_company(tables: dict[str, pd.DataFrame], out_dir: Path | str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)


def read_company(clean_dir: Path | str) -> dict[str, pd.DataFrame]:
    d = Path(clean_dir)
    names = ["suppliers", "products", "customers", "contacts", "orders", "order_items", "payments"]
    tables = {}
    for n in names:
        df = pd.read_csv(d / f"{n}.csv", dtype=str, keep_default_na=False)
        tables[n] = df.replace({"": None})
    for col in ("unit_price", "line_total"):
        tables["order_items"][col] = tables["order_items"][col].astype(float)
    tables["order_items"]["quantity"] = tables["order_items"]["quantity"].astype(int)
    tables["order_items"]["line_no"] = tables["order_items"]["line_no"].astype(int)
    for col in ("amount", "amount_gross"):
        tables["payments"][col] = tables["payments"][col].astype(float)
    return tables
