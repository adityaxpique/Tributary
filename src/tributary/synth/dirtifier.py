"""Split a clean company into three messy sources and record the ground truth.

Sources produced:
- `crm.sqlite`: tables `customers` and `contacts`
- `erp_orders.csv`: one row per order line, with its own customer id scheme
- `finance.xlsx`: sheets `Customer Accounts` and `Payments`

Every injected piece of mess is counted in `GroundTruth.mess_log`, and every source
record of a customer is mapped to its true customer id in `entity_truth`.
"""

from __future__ import annotations

import datetime as dt
import random
import sqlite3
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook

from tributary.models import ColumnTruth, GroundTruth, TransformStep
from tributary.reference import IE_LEGAL_FORMS, KEYBOARD_NEIGHBOURS, NICKNAMES
from tributary.synth.company import make_ie_phone, make_uk_phone


@dataclass(frozen=True)
class MessRates:
    typo: float = 0.06
    case: float = 0.08
    whitespace: float = 0.08
    nickname: float = 0.15
    swap_names: float = 0.04
    missing: float = 0.06
    outdated: float = 0.5  # P(a source shows pre-move values for a moved customer)
    duplicate: float = 0.035
    mixed_dates: float = 0.12
    fada_strip: float = 0.4
    legal_variant: float = 0.6
    conflict: float = 0.04

    def scaled(self, factor: float) -> MessRates:
        keep = {"outdated", "fada_strip", "legal_variant"}
        return replace(
            self,
            **{k: (v if k in keep else min(v * factor, 0.5)) for k, v in self.__dict__.items()},
        )


PROFILES: dict[str, MessRates] = {
    "light": MessRates().scaled(0.5),
    "medium": MessRates(),
    "heavy": MessRates().scaled(1.8),
}


def _t(fn: str, **args: Any) -> TransformStep:
    return TransformStep(fn=fn, args=args)


STRIP = [_t("strip_whitespace")]


def column_truth() -> dict[str, ColumnTruth]:
    """The correct mapping (target + transform chain) for every generated source column."""
    ie_phone = [_t("normalise_phone", region="IE")]
    spec: dict[str, tuple[str, list[TransformStep]]] = {
        # CRM
        "crm:customers:cust_no": ("customer.customer_id", STRIP),
        "crm:customers:full_name": ("customer.full_name", [_t("reorder_name", order="last_first")]),
        "crm:customers:company": ("customer.company_name", STRIP),
        "crm:customers:e_mail": ("customer.email", [_t("normalise_email")]),
        "crm:customers:tel": ("customer.phone", ie_phone),
        "crm:customers:addr1": ("customer.address_line1", STRIP),
        "crm:customers:addr2": ("customer.town", STRIP),
        "crm:customers:county": ("customer.county", STRIP),
        "crm:customers:post_code": ("customer.postcode", [_t("normalise_postcode")]),
        "crm:customers:modified": (
            "customer.updated_at",
            [_t("parse_datetime", formats=["%Y-%m-%d %H:%M:%S"])],
        ),
        "crm:customers:notes": ("ignore", []),
        "crm:contacts:contact_id": ("contact.contact_id", STRIP),
        "crm:contacts:cust_no": ("contact.customer_id", STRIP),
        "crm:contacts:contact_name": ("contact.name", STRIP),
        "crm:contacts:role": ("contact.role", STRIP),
        "crm:contacts:contact_tel": ("contact.phone", ie_phone),
        # ERP
        "erp_orders:erp_orders:order_no": ("order.order_id", STRIP),
        "erp_orders:erp_orders:order_date": (
            "order.order_date",
            [_t("parse_date", formats=["%d/%m/%Y", "%Y-%m-%d"])],
        ),
        "erp_orders:erp_orders:cust_ref": ("customer.customer_id", STRIP),
        "erp_orders:erp_orders:customer_name": ("customer.full_name", STRIP),
        "erp_orders:erp_orders:account_company": ("customer.company_name", STRIP),
        "erp_orders:erp_orders:customer_email": ("customer.email", [_t("normalise_email")]),
        "erp_orders:erp_orders:line_no": ("order_item.line_no", [_t("to_int")]),
        "erp_orders:erp_orders:sku": ("order_item.sku", STRIP),
        "erp_orders:erp_orders:product_desc": ("order_item.product_name", STRIP),
        "erp_orders:erp_orders:qty": ("order_item.quantity", [_t("to_int")]),
        "erp_orders:erp_orders:unit_price": (
            "order_item.unit_price",
            [_t("strip_currency", symbol="€")],
        ),
        "erp_orders:erp_orders:line_total": (
            "order_item.line_total",
            [_t("strip_currency", symbol="€")],
        ),
        "erp_orders:erp_orders:status": ("order.status", STRIP),
        "erp_orders:erp_orders:warehouse": ("ignore", []),
        # Finance
        "finance:Customer Accounts:Account No": ("customer.customer_id", STRIP),
        "finance:Customer Accounts:Contact Name": ("customer.full_name", STRIP),
        "finance:Customer Accounts:Company Name": ("customer.company_name", STRIP),
        "finance:Customer Accounts:Email Address": ("customer.email", [_t("normalise_email")]),
        "finance:Customer Accounts:Phone Number": ("customer.phone", ie_phone),
        "finance:Customer Accounts:Billing Address": ("customer.address_line1", STRIP),
        "finance:Customer Accounts:Town": ("customer.town", STRIP),
        "finance:Customer Accounts:County": ("customer.county", STRIP),
        "finance:Customer Accounts:Postcode": ("customer.postcode", [_t("normalise_postcode")]),
        "finance:Customer Accounts:Last Updated": (
            "customer.updated_at",
            [_t("parse_date", formats=["%Y-%m-%d"])],
        ),
        "finance:Payments:Payment ID": ("payment.payment_id", STRIP),
        "finance:Payments:Payment Date": (
            "payment.payment_date",
            [_t("parse_date", formats=["%Y-%m-%d"])],
        ),
        "finance:Payments:Account No": ("payment.customer_id", STRIP),
        "finance:Payments:Order Ref": ("payment.order_id", STRIP),
        "finance:Payments:Amount Incl VAT (Cents)": (
            "payment.amount",
            [_t("cents_to_units"), _t("remove_vat", rate=0.23)],
        ),
        "finance:Payments:Payment Method": ("payment.method", STRIP),
    }
    return {k: ColumnTruth(target=t, transforms=tr) for k, (t, tr) in spec.items()}


GOLDEN_FIELDS = [
    "full_name",
    "company_name",
    "email",
    "phone",
    "address_line1",
    "town",
    "county",
    "postcode",
]


def strip_fadas(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


class Mess:
    """Low-level string corruptions, each logged."""

    def __init__(self, rng: random.Random, rates: MessRates, log: Counter) -> None:
        self.rng, self.rates, self.log = rng, rates, log

    def hit(self, rate: float) -> bool:
        return self.rng.random() < rate

    def typo(self, s: str) -> str:
        letters = [i for i, ch in enumerate(s) if ch.isalpha()]
        if len(letters) < 3:
            return s
        i = self.rng.choice(letters[1:])
        op = self.rng.choice(["sub", "swap", "drop", "dup"])
        ch = s[i]
        if op == "sub" and ch.lower() in KEYBOARD_NEIGHBOURS:
            new = self.rng.choice(KEYBOARD_NEIGHBOURS[ch.lower()])
            s = s[:i] + (new.upper() if ch.isupper() else new) + s[i + 1 :]
        elif op == "swap" and i + 1 < len(s) and s[i + 1].isalpha():
            s = s[:i] + s[i + 1] + s[i] + s[i + 2 :]
        elif op == "drop":
            s = s[:i] + s[i + 1 :]
        else:
            s = s[:i] + ch + s[i:]
        self.log["typo"] += 1
        return s

    def case(self, s: str) -> str:
        self.log["case"] += 1
        return self.rng.choice([s.upper(), s.lower(), s.title()])

    def whitespace(self, s: str) -> str:
        self.log["whitespace"] += 1
        choice = self.rng.random()
        if choice < 0.4:
            return f" {s}  "
        if choice < 0.7 and " " in s:
            return s.replace(" ", "  ", 1)
        return s + " "

    def text(self, s: str | None, typo: bool = True) -> str | None:
        """Generic noise for a free-text field: missing, typo, case, whitespace."""
        if s is None:
            return None
        if typo and self.hit(self.rates.typo):
            s = self.typo(s)
        if self.hit(self.rates.case):
            s = self.case(s)
        if self.hit(self.rates.whitespace):
            s = self.whitespace(s)
        return s

    def maybe_missing(self, s: str | None) -> str | None:
        if s is not None and self.hit(self.rates.missing):
            self.log["missing"] += 1
            return None
        return s


def format_phone(rng: random.Random, e164: str) -> str:
    """Render an E.164 number in one of the formats humans actually type."""
    if e164.startswith("+353"):
        sub = e164[4:]
        prefix_len = 2 if sub.startswith("8") else (1 if sub.startswith("1") else 2)
        pre, rest = sub[:prefix_len], sub[prefix_len:]
        mid = rest[:3]
        tail = rest[3:]
        return rng.choice(
            [
                f"0{pre} {mid} {tail}",
                f"0{pre}{rest}",
                f"+353 {pre} {mid} {tail}",
                f"00353 {pre} {rest}",
                f"(0{pre}) {rest}",
                e164,
                f"0{pre}-{rest}",
            ]
        )
    sub = e164[3:]
    return rng.choice([f"+44 {sub[:4]} {sub[4:]}", f"0044 {sub[:4]} {sub[4:]}", e164])


def vary_legal_form(rng: random.Random, company: str) -> str:
    for canonical, variants in IE_LEGAL_FORMS.items():
        if company.endswith(" " + canonical):
            base = company[: -len(canonical) - 1]
            if rng.random() < 0.15:
                return base  # suffix dropped entirely
            return f"{base} {rng.choice(variants)}"
    return company


@dataclass
class CustomerView:
    """One source's (possibly outdated, possibly messy) view of a customer."""

    first: str
    last: str
    company: str | None
    email: str | None
    phone: str | None
    address_line1: str | None
    town: str | None
    county: str | None
    postcode: str | None
    timestamp: dt.datetime


class Dirtifier:
    def __init__(
        self, tables: dict[str, pd.DataFrame], profile: str = "medium", seed: int = 7
    ) -> None:
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
        self.t = tables
        self.rates = PROFILES[profile]
        self.rng = random.Random(seed * 1000 + 17)
        self.log: Counter = Counter()
        self.mess = Mess(self.rng, self.rates, self.log)
        self.entity_truth: dict[str, str] = {}
        self._used_ids: set[str] = set()

    # ------------------------------------------------------------- ids
    def _new_id(self, prefix: str, width: int, lo: int = 1) -> str:
        while True:
            candidate = f"{prefix}{self.rng.randint(lo, 10**width - 1):0{width}d}"
            if candidate not in self._used_ids:
                self._used_ids.add(candidate)
                return candidate

    # ------------------------------------------------------------- views
    def _view(self, c: dict[str, Any]) -> CustomerView:
        rng = self.rng
        created = dt.datetime.fromisoformat(c["created_at"])
        end = dt.datetime(2025, 6, 30, 18, 0)
        outdated = bool(c.get("moved_at")) and rng.random() < self.rates.outdated
        if c.get("moved_at"):
            moved = dt.datetime.fromisoformat(c["moved_at"])
            lo, hi = (created, moved) if outdated else (moved, end)
        else:
            lo, hi = created, end
        ts = lo + dt.timedelta(seconds=rng.randint(0, max(int((hi - lo).total_seconds()), 1)))
        view = CustomerView(
            first=c["first_name"],
            last=c["last_name"],
            company=c.get("company_name"),
            email=c["email"],
            phone=c["phone"],
            address_line1=c["address_line1"],
            town=c["town"],
            county=c["county"],
            postcode=c["postcode"],
            timestamp=ts,
        )
        if outdated:
            self.log["outdated"] += 1
            if c.get("prev_address_line1"):
                view.address_line1, view.town = c["prev_address_line1"], c["prev_town"]
                view.county, view.postcode = c["prev_county"], c["prev_postcode"]
            if c.get("prev_phone"):
                view.phone = c["prev_phone"]
            if c.get("prev_email"):
                view.email = c["prev_email"]
        return self._corrupt(view, c)

    def _corrupt(self, v: CustomerView, c: dict[str, Any]) -> CustomerView:
        m, r, rng = self.mess, self.rates, self.rng
        first, last = v.first, v.last
        canon = first.lower()
        if canon in NICKNAMES and m.hit(r.nickname):
            first = rng.choice(NICKNAMES[canon]).title()
            self.log["nickname"] += 1
        if m.hit(r.fada_strip) and strip_fadas(first + last) != first + last:
            first, last = strip_fadas(first), strip_fadas(last)
            self.log["fada_strip"] += 1
        if m.hit(r.swap_names):
            first, last = last, first
            self.log["swap_names"] += 1
        v.first, v.last = m.text(first), m.text(last)
        if v.company:
            company = v.company
            if c.get("trading_name") and rng.random() < 0.5:
                company = rng.choice([f"{company} t/a {c['trading_name']}", c["trading_name"]])
                self.log["trading_as"] += 1
            if m.hit(r.legal_variant):
                company = vary_legal_form(rng, company)
                self.log["legal_variant"] += 1
            if m.hit(r.fada_strip):
                company = strip_fadas(company)
            v.company = m.text(company)
        if v.email:
            email = v.email
            if m.hit(r.typo / 2):
                email = m.typo(email)
            if m.hit(r.case):
                email = email.upper() if rng.random() < 0.3 else email.capitalize()
                self.log["case"] += 1
            v.email = m.maybe_missing(email)
        if v.phone and m.hit(r.conflict):
            v.phone = make_ie_phone(rng) if v.phone.startswith("+353") else make_uk_phone(rng)
            self.log["conflict"] += 1
        v.phone = m.maybe_missing(v.phone)
        if v.address_line1 and m.hit(r.conflict):
            v.address_line1 = f"{rng.randint(1, 220)} " + v.address_line1.split(" ", 1)[1]
            self.log["conflict"] += 1
        if v.address_line1:
            v.address_line1 = m.maybe_missing(m.text(_abbreviate(rng, v.address_line1)))
        if m.hit(r.fada_strip) and v.town:
            v.town = strip_fadas(v.town)
        v.town = m.maybe_missing(m.text(v.town, typo=False))
        v.county = m.maybe_missing(m.text(v.county, typo=False))
        if v.postcode:
            pc = v.postcode
            style = rng.random()
            if style < 0.25:
                pc = pc.replace(" ", "")
            elif style < 0.4:
                pc = pc.lower()
            v.postcode = m.maybe_missing(pc)
        return v

    # ------------------------------------------------------------- sources
    def _customer_records(
        self, cust_ids: list[str], prefix: str, width: int, weights: dict[str, int] | None = None
    ) -> dict[str, list[tuple[str, CustomerView]]]:
        """customer_id -> [(source id, view), ...] including within-source duplicates."""
        by_id = self._customers
        out: dict[str, list[tuple[str, CustomerView]]] = {}
        for cid in cust_ids:
            n = 1
            if self.mess.hit(self.rates.duplicate) and (
                weights is None or weights.get(cid, 0) >= 2
            ):
                n = 2 if self.rng.random() < 0.85 else 3
                self.log["duplicate"] += n - 1
            out[cid] = [(self._new_id(prefix, width), self._view(by_id[cid])) for _ in range(n)]
        return out

    def build_crm(self, path: Path) -> list[str]:
        cust_ids = [c for c in self._customers if self.rng.random() < 0.9]
        records = self._customer_records(cust_ids, "CRM", 6)
        rows = []
        for cid, recs in records.items():
            for src_id, v in recs:
                self.entity_truth[f"crm:customers:{src_id}"] = cid
                name = f"{v.last}, {v.first}" if v.last and v.first else (v.first or v.last)
                rows.append(
                    (
                        src_id,
                        name,
                        v.company,
                        v.email,
                        format_phone(self.rng, v.phone) if v.phone else None,
                        v.address_line1,
                        v.town,
                        v.county,
                        v.postcode,
                        v.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        self.rng.choice(["VIP", "prefers email", "called re invoice"])
                        if self.rng.random() < 0.05
                        else None,
                    )
                )
        self.rng.shuffle(rows)
        crm_ids = {cid: [s for s, _ in recs] for cid, recs in records.items()}
        contacts = []
        for k in self.t["contacts"].to_dict("records"):
            if k["customer_id"] in crm_ids:
                contacts.append(
                    (
                        k["contact_id"],
                        crm_ids[k["customer_id"]][0],
                        self.mess.text(k["name"]),
                        k["role"],
                        format_phone(self.rng, k["phone"]),
                    )
                )
        if path.exists():
            path.unlink()
        con = sqlite3.connect(path)
        con.execute(
            "CREATE TABLE customers (cust_no TEXT PRIMARY KEY, full_name TEXT, company TEXT, "
            "e_mail TEXT, tel TEXT, addr1 TEXT, addr2 TEXT, county TEXT, post_code TEXT, "
            "modified TEXT, notes TEXT)"
        )
        con.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
        con.execute(
            "CREATE TABLE contacts (contact_id TEXT PRIMARY KEY, cust_no TEXT, contact_name TEXT, "
            "role TEXT, contact_tel TEXT)"
        )
        con.executemany("INSERT INTO contacts VALUES (?,?,?,?,?)", contacts)
        con.commit()
        con.close()
        return cust_ids

    def build_erp(self, path: Path) -> None:
        orders = self.t["orders"]
        items = self.t["order_items"]
        counts = orders.groupby("customer_id").size().to_dict()
        records = self._customer_records(sorted(counts), "E", 5, weights=counts)
        # assign each order to one of the customer's ERP ids
        order_ref: dict[str, tuple[str, CustomerView]] = {}
        for o in orders.itertuples():
            recs = records[o.customer_id]
            order_ref[o.order_id] = recs[0] if len(recs) == 1 else self.rng.choice(recs)
        used = {ref for ref, _ in order_ref.values()}
        for cid, recs in records.items():
            for ref, _ in recs:
                if ref in used:
                    self.entity_truth[f"erp_orders:erp_orders:{ref}"] = cid
        order_rows = orders.set_index("order_id")
        rows = []
        for it in items.itertuples():
            o = order_rows.loc[it.order_id]
            ref, v = order_ref[it.order_id]
            d = dt.date.fromisoformat(o.order_date)
            if self.mess.hit(self.rates.mixed_dates):
                date_s = d.isoformat()
                self.log["mixed_dates"] += 1
            else:
                date_s = d.strftime("%d/%m/%Y")
            name = " ".join(p for p in (v.first, v.last) if p)
            rows.append(
                {
                    "order_no": it.order_id,
                    "order_date": date_s,
                    "cust_ref": ref,
                    "customer_name": name or None,
                    "account_company": v.company,
                    "customer_email": v.email,
                    "line_no": str(it.line_no),
                    "sku": it.sku,
                    "product_desc": it.product_name,
                    "qty": str(it.quantity),
                    "unit_price": f"€{it.unit_price:,.2f}",
                    "line_total": f"€{it.line_total:,.2f}",
                    "status": o.status,
                    "warehouse": self.rng.choice(["DUB1", "COR1", "GAL2"]),
                }
            )
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")

    def build_finance(self, path: Path) -> None:
        payments = self.t["payments"]
        counts = payments.groupby("customer_id").size().to_dict()
        records = self._customer_records(sorted(counts), "ACC-", 5, weights=counts)
        wb = Workbook()
        ws = wb.active
        ws.title = "Customer Accounts"
        ws.append(
            [
                "Account No",
                "Contact Name",
                "Company Name",
                "Email Address",
                "Phone Number",
                "Billing Address",
                "Town",
                "County",
                "Postcode",
                "Last Updated",
            ]
        )
        acct_rows = []
        for cid, recs in records.items():
            for acc, v in recs:
                self.entity_truth[f"finance:Customer Accounts:{acc}"] = cid
                name = " ".join(p for p in (v.first, v.last) if p) or None
                acct_rows.append(
                    [
                        acc,
                        name,
                        v.company,
                        v.email,
                        format_phone(self.rng, v.phone) if v.phone else None,
                        v.address_line1,
                        v.town,
                        v.county,
                        v.postcode,
                        v.timestamp.date(),
                    ]
                )
        self.rng.shuffle(acct_rows)
        for row in acct_rows:
            ws.append(row)
        ps = wb.create_sheet("Payments")
        ps.append(
            [
                "Payment ID",
                "Payment Date",
                "Account No",
                "Order Ref",
                "Amount Incl VAT (Cents)",
                "Payment Method",
            ]
        )
        for p in payments.itertuples():
            recs = records[p.customer_id]
            acc = recs[0][0] if len(recs) == 1 else self.rng.choice(recs)[0]
            gross_cents = int(round(p.amount * 1.23 * 100))
            ps.append(
                [
                    p.payment_id,
                    dt.date.fromisoformat(p.payment_date),
                    acc,
                    p.order_id,
                    gross_cents,
                    p.method.replace("_", " ").title(),
                ]
            )
        wb.save(path)

    # ------------------------------------------------------------- main
    def run(self, out_dir: Path | str) -> GroundTruth:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cust = self.t["customers"].astype(object)
        cust = cust.where(pd.notna(cust), None)
        self._customers = {c["customer_id"]: c for c in cust.to_dict("records")}
        self.build_crm(out / "crm.sqlite")
        self.build_erp(out / "erp_orders.csv")
        self.build_finance(out / "finance.xlsx")
        present = set(self.entity_truth.values())
        golden = {
            cid: {f: c.get(f) for f in GOLDEN_FIELDS}
            for cid, c in self._customers.items()
            if cid in present
        }
        truth = GroundTruth(
            column_truth=column_truth(),
            entity_truth={"customer": dict(sorted(self.entity_truth.items()))},
            golden_truth={"customer": golden},
            mess_log=dict(sorted(self.log.items())),
        )
        (out / "ground_truth.json").write_text(truth.model_dump_json(indent=1), encoding="utf-8")
        return truth


def _abbreviate(rng: random.Random, line: str) -> str:
    """Sometimes abbreviate street types the way people type them (Street -> St.)."""
    if rng.random() > 0.3:
        return line
    for full, short in (
        ("Street", "St."),
        ("Road", "Rd"),
        ("Avenue", "Ave"),
        ("Terrace", "Tce"),
        ("Apartment", "Apt"),
        ("Square", "Sq"),
        ("Drive", "Dr"),
    ):
        if full in line:
            return line.replace(full, short)
    return line


def dirtify(
    tables: dict[str, pd.DataFrame], out_dir: Path | str, profile: str = "medium", seed: int = 7
) -> GroundTruth:
    return Dirtifier(tables, profile=profile, seed=seed).run(out_dir)


def load_truth(path: Path | str) -> GroundTruth:
    return GroundTruth.model_validate_json(Path(path).read_text(encoding="utf-8"))
