"""Deterministic demo data: 5,000 orders + three policy/audit PDFs whose numbers are computed
from the database itself, so the documents and the SQL results always agree.

Run:  cd backend && python -m app.db.seed_data
Injected, detectable stories (everything else is normal operations, with realistic delay drivers):
  * Q3 Electronics clearance discounts push Electronics margin under the 18% policy floor
  * Q3 West region: SwiftLogix is over-allocated (> 45% volume cap) and badly late
"""
import math
import os
import random
import sqlite3

import numpy as np
import pymupdf

from app.config import DB_PATH, DOCS_DIR, DATA_DIR

SEED = 42
N_ORDERS = 5000

SCHEMA = """
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY, segment TEXT NOT NULL, region TEXT NOT NULL,
    tier TEXT NOT NULL, signup_date TEXT NOT NULL
);
CREATE TABLE products (
    product_id TEXT PRIMARY KEY, sku TEXT NOT NULL, category TEXT NOT NULL,
    product_name TEXT NOT NULL, unit_cost REAL NOT NULL, list_price REAL NOT NULL
);
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, order_date TEXT NOT NULL,
    quarter TEXT NOT NULL, region TEXT NOT NULL, carrier TEXT NOT NULL, status TEXT NOT NULL,
    discount_pct REAL NOT NULL, FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);
CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL, product_id TEXT NOT NULL,
    category TEXT NOT NULL, product_name TEXT NOT NULL, quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL, revenue REAL NOT NULL, cost REAL NOT NULL, profit REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);
CREATE TABLE shipments_returns (
    shipment_id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL, carrier TEXT NOT NULL,
    promised_days INTEGER NOT NULL, actual_days INTEGER NOT NULL, is_delayed INTEGER NOT NULL,
    is_returned INTEGER NOT NULL, return_reason TEXT,
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);
"""

# (id, sku, category, name, unit_cost) ; list price = cost * markup so normal margins clear the floors
MARKUP = {"Electronics": 1.40, "Home & Kitchen": 1.50, "Office Supplies": 1.45, "Apparel": 1.60}
CATALOG = [
    ("PROD-01", "SKU-EL-101", "Electronics", "ProBook X15 Laptop", 820.0),
    ("PROD-02", "SKU-EL-102", "Electronics", "NoiseCancel ANC Headset", 140.0),
    ("PROD-03", "SKU-EL-103", "Electronics", "UltraWide 34 Monitor", 410.0),
    ("PROD-04", "SKU-HK-201", "Home & Kitchen", "AeroFry Pro Air Fryer", 85.0),
    ("PROD-05", "SKU-HK-202", "Home & Kitchen", "BaristaFlow Espresso Maker", 190.0),
    ("PROD-06", "SKU-OF-301", "Office Supplies", "ErgoMesh Task Chair", 160.0),
    ("PROD-07", "SKU-OF-302", "Office Supplies", "LaserJet Pro Duplex Printer", 210.0),
    ("PROD-08", "SKU-AP-401", "Apparel", "AllWeather Shell Jacket", 65.0),
]
PROMISED = {"South": 2, "West": 3, "North": 3, "East": 4}
# Baseline probability of a late shipment: region + carrier + festive-season (Oct/Nov) + big baskets.
# These realistic drivers give a delay-risk model something genuine to learn.
LATE_BASE = {"South": 0.08, "West": 0.10, "North": 0.13, "East": 0.18}
LATE_CARRIER = {"SwiftLogix": 0.05, "Delhivery": 0.0, "BlueDart": -0.02}
CARRIERS = ["SwiftLogix", "Delhivery", "BlueDart"]
MONTHS = [(f"2026-{m:02d}", f"Q{(m - 1) // 3 + 1}") for m in range(1, 12)]  # Jan-Nov 2026


def seed_database() -> dict:
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript(SCHEMA)

    segments = ["Enterprise", "Mid-Market", "SMB", "Consumer"]
    regions = ["North", "South", "East", "West"]
    tiers = ["Platinum", "Gold", "Silver", "Standard"]
    customers = [
        (f"CUST-{i:04d}", rng.choice(segments), rng.choice(regions), rng.choice(tiers),
         f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}")
        for i in range(1, 601)
    ]
    cur.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)

    catalog = [(pid, sku, cat, name, cost, round(cost * MARKUP[cat])) for pid, sku, cat, name, cost in CATALOG]
    cur.executemany("INSERT INTO products VALUES (?,?,?,?,?,?)", catalog)

    orders, items, ships = [], [], []
    for n in range(1, N_ORDERS + 1):
        order_id = f"ORD-{n:05d}"
        cust_id, _, region, _, _ = customers[n % len(customers)]
        ym, qtr = rng.choice(MONTHS)
        order_date = f"{ym}-{rng.randint(1, 28):02d}"
        q3_west = qtr == "Q3" and region == "West"

        carrier = rng.choices(CARRIERS, weights=[0.55, 0.225, 0.225] if q3_west else [0.34, 0.33, 0.33])[0]

        # choose the basket first so Q3 clearance discounts apply to orders containing Electronics
        basket = [rng.choice(catalog) for _ in range(rng.randint(1, 3))]
        has_electronics = any(p[2] == "Electronics" for p in basket)
        if qtr == "Q3" and has_electronics:
            discount = float(np_rng.choice([12.0, 15.0, 15.0, 20.0]))
        else:
            discount = float(np_rng.choice([0.0, 5.0, 5.0, 10.0]))

        for pid, _, cat, pname, cost, list_price in basket:
            qty = rng.randint(1, 6)
            price = round(list_price * (1 - discount / 100.0), 2)
            revenue, total_cost = round(price * qty, 2), round(cost * qty, 2)
            items.append((order_id, pid, cat, pname, qty, price, revenue, total_cost,
                          round(revenue - total_cost, 2)))

        promised = PROMISED[region]
        if q3_west and carrier == "SwiftLogix":
            late = rng.random() < 0.65
            actual = promised + rng.choice([2, 3, 4, 5]) if late else promised
        else:
            p_late = (LATE_BASE[region] + LATE_CARRIER[carrier] + (0.08 if ym in ("2026-10", "2026-11") else 0.0)
                      + (0.05 if len(basket) == 3 else 0.0))
            late = rng.random() < p_late
            actual = promised + rng.choice([1, 1, 2]) if late else max(1, promised - rng.choice([0, 0, 1]))
        is_late = actual > promised
        is_returned = rng.random() < (0.16 if is_late else 0.03)
        reason = None
        if is_returned:
            reason = "Late delivery" if (is_late and rng.random() < 0.7) else rng.choice(
                ["Damaged in transit", "Wrong item", "No longer needed"])
        status = "Returned" if is_returned else rng.choices(
            ["Delivered", "Shipped", "Processing"], weights=[0.93, 0.05, 0.02])[0]

        orders.append((order_id, cust_id, order_date, qtr, region, carrier, status, discount))
        ships.append((order_id, carrier, promised, actual, int(is_late), int(is_returned), reason))

    cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)", orders)
    cur.executemany(
        "INSERT INTO order_items (order_id, product_id, category, product_name, quantity, unit_price,"
        " revenue, cost, profit) VALUES (?,?,?,?,?,?,?,?,?)", items)
    cur.executemany(
        "INSERT INTO shipments_returns (order_id, carrier, promised_days, actual_days, is_delayed,"
        " is_returned, return_reason) VALUES (?,?,?,?,?,?,?)", ships)
    conn.commit()
    stats = _compute_audit_stats(conn)
    conn.close()
    print(f"Seeded {DB_PATH} ({len(orders)} orders, {len(items)} items)")
    return stats


def _one(cur, sql):
    return cur.execute(sql).fetchone()[0]


def _compute_audit_stats(conn) -> dict:
    c = conn.cursor()
    elec = lambda cond: _one(c, f"""SELECT ROUND(100.0*SUM(oi.profit)/SUM(oi.revenue),2) FROM order_items oi
        JOIN orders o USING(order_id) WHERE oi.category='Electronics' AND {cond}""")
    west_q3 = "o.region='West' AND o.quarter='Q3'"
    return {
        "elec_q3_margin": elec("o.quarter='Q3'"),
        "elec_other_margin": elec("o.quarter<>'Q3'"),
        "blended_q3_margin": _one(c, """SELECT ROUND(100.0*SUM(oi.profit)/SUM(oi.revenue),2) FROM order_items oi
            JOIN orders o USING(order_id) WHERE o.quarter='Q3'"""),
        "q3_elec_discount_over_cap_pct": _one(c, """SELECT ROUND(100.0*AVG(o.discount_pct>15),1) FROM orders o
            WHERE o.quarter='Q3' AND EXISTS (SELECT 1 FROM order_items i WHERE i.order_id=o.order_id
            AND i.category='Electronics')"""),
        "west_q3_swift_share": _one(c, f"""SELECT ROUND(100.0*AVG(o.carrier='SwiftLogix'),1) FROM orders o
            WHERE {west_q3}"""),
        "west_q3_swift_late_pct": _one(c, f"""SELECT ROUND(100.0*AVG(s.is_delayed),1) FROM orders o
            JOIN shipments_returns s USING(order_id) WHERE {west_q3} AND o.carrier='SwiftLogix'"""),
        "west_q3_swift_avg_delay": _one(c, f"""SELECT ROUND(AVG(s.actual_days-s.promised_days),2) FROM orders o
            JOIN shipments_returns s USING(order_id) WHERE {west_q3} AND o.carrier='SwiftLogix'"""),
        "other_late_pct": _one(c, f"""SELECT ROUND(100.0*AVG(s.is_delayed),1) FROM orders o
            JOIN shipments_returns s USING(order_id) WHERE NOT ({west_q3} AND o.carrier='SwiftLogix')"""),
        "late_return_pct": _one(c, "SELECT ROUND(100.0*AVG(is_returned),1) FROM shipments_returns WHERE is_delayed=1"),
        "ontime_return_pct": _one(c, "SELECT ROUND(100.0*AVG(is_returned),1) FROM shipments_returns WHERE is_delayed=0"),
    }


# ----------------------------------------------------------------------------------- PDFs
def create_pdf(filepath: str, title: str, lines: list[str]) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    margin, font_size = 50, 11
    width = page.rect.width - 2 * margin
    page.insert_textbox(pymupdf.Rect(margin, 50, margin + width, 95), title, fontsize=15, fontname="helv")
    y = 100
    for line in lines:
        n_lines = math.ceil(pymupdf.get_text_length(line, fontname="helv", fontsize=font_size) / (width - 10)) + 1
        height = n_lines * (font_size + 5) + 6
        if y + height > page.rect.height - margin:
            page, y = doc.new_page(), margin
        rc = page.insert_textbox(pymupdf.Rect(margin, y, margin + width, y + height), line,
                                 fontsize=font_size, fontname="helv")
        if rc < 0:  # negative = text did not fit and would be silently dropped
            raise RuntimeError(f"PDF text did not fit its box: {line[:60]}...")
        y += height + 2
    doc.save(filepath)
    doc.close()


def seed_documents(s: dict) -> None:
    os.makedirs(DOCS_DIR, exist_ok=True)
    create_pdf(os.path.join(DOCS_DIR, "Pricing_and_Margin_Guidelines.pdf"),
               "Pricing and Profit Margin Guidelines (2026)", [
        "1. Electronics must maintain a minimum net profit margin floor of 18.0%.",
        "2. Home & Kitchen and Office Supplies must maintain a minimum net profit margin floor of 17.5%.",
        "3. Blended portfolio profit margin should stay at or above 19.0%.",
        "4. Standard promotional discounts are capped at 15.0%; discounts above 15.0% require VP approval.",
    ])
    create_pdf(os.path.join(DOCS_DIR, "Logistics_and_Vendor_SLAs_2026.pdf"),
               "Logistics SLA, Carrier Caps and Returns SOP (2026)", [
        "1. Promised delivery days: South 2 days, West 3 days, North 3 days, East 4 days.",
        "2. A carrier's average delivery delay beyond promised_days must stay within 1.5 days.",
        "3. No single 3PL carrier may exceed 45.0% of order volume in a region without a formal waiver.",
        "4. Carriers with chronic SLA breaches are subject to a 5% service fee rebate.",
        "5. Any region exceeding a 10.0% return rate triggers a Root-Cause Corrective Action (RCCA) review.",
    ])
    create_pdf(os.path.join(DOCS_DIR, "Q3_Operations_Audit_Memo.pdf"),
               "Internal Audit Memo: Q3 2026 Margin and Logistics Review", [
        f"Finding 1. Electronics net profit margin was {s['elec_q3_margin']}% in Q3 versus "
        f"{s['elec_other_margin']}% in the other quarters, breaching the 18.0% policy floor. "
        f"Cause: clearance discounts of up to 20% on orders containing Electronics; "
        f"{s['q3_elec_discount_over_cap_pct']}% of those orders exceeded the 15.0% discount cap.",
        f"Finding 2. In the West region during Q3, SwiftLogix carried {s['west_q3_swift_share']}% of orders, "
        f"above the 45.0% volume cap. {s['west_q3_swift_late_pct']}% of those shipments were late, with an "
        f"average delay of {s['west_q3_swift_avg_delay']} days beyond promise, versus {s['other_late_pct']}% "
        f"late across all other shipments.",
        f"Finding 3. Late shipments were returned {s['late_return_pct']}% of the time compared with "
        f"{s['ontime_return_pct']}% for on-time shipments. Blended Q3 profit margin was {s['blended_q3_margin']}%.",
    ])


def seed_all() -> dict:
    stats = seed_database()
    seed_documents(stats)
    print("Created 3 PDFs in", DOCS_DIR)
    return stats


if __name__ == "__main__":
    for k, v in seed_all().items():
        print(f"  {k}: {v}")
