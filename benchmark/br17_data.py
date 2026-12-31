# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""BR-17: independent controls from CSV. Never include the control file in the prompt."""

from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
import csv
import json
import sys
import duckdb
from br16 import digest
from br16_data import TABLES


def controls(raw):
    def rows(k):
        with (raw / f"olist_{TABLES[k]}_dataset.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            yield from csv.DictReader(f)

    cust = {r["customer_id"]: r["customer_unique_id"] for r in rows("customers")}
    orders = {
        r["order_id"]: r
        for r in rows("orders")
        if r["order_status"] == "delivered"
        and "2018-05" <= r["order_purchase_timestamp"][:7] <= "2018-06"
    }
    months = {k: r["order_purchase_timestamp"][:7] for k, r in orders.items()}
    counts = Counter(months.values())
    buyers = Counter(
        cust[o["customer_id"]] for k, o in orders.items() if months[k] == "2018-05"
    )
    late = {
        k: r["order_delivered_customer_date"][:10]
        > r["order_estimated_delivery_date"][:10]
        for k, r in orders.items()
        if months[k] == "2018-05"
        and r["order_delivered_customer_date"]
        and r["order_estimated_delivery_date"]
    }
    goods = Counter()
    freight = Counter()
    suppliers = defaultdict(set)
    sellers = set()
    for r in rows("items"):
        k = r["order_id"]
        sellers.add(r["seller_id"])
        if k in orders:
            goods[months[k]] += Decimal(r["price"])
            freight[months[k]] += Decimal(r["freight_value"])
        if k in late:
            suppliers[k].add(r["seller_id"])
    codes = {s: i for i, s in enumerate(sorted(sellers), 1)}
    by_seller = defaultdict(list)
    for k, ss in suppliers.items():
        if len(ss) == 1:
            by_seller[codes[next(iter(ss))]].append(late[k])
    highest = max(sum(vals) for vals in by_seller.values() if len(vals) >= 30)
    worst = {
        s: [sum(v), len(v)]
        for s, v in by_seller.items()
        if len(v) >= 30 and sum(v) == highest
    }
    pay = Counter()
    for r in rows("payments"):
        if r["order_id"] in orders:
            pay[months[r["order_id"]]] += Decimal(r["payment_value"])
    reviews = defaultdict(list)
    for r in rows("reviews"):
        if r["order_id"] in late:
            reviews[r["order_id"]].append(int(r["review_score"]))
    scores = {
        group: [
            sum(min(v) <= 2 for k, v in reviews.items() if late[k] == group),
            sum(late[k] == group for k in reviews),
        ]
        for group in [False, True]
    }
    return dict(
        orders=counts,
        goods=goods,
        freight=freight,
        paid=pay,
        repeat=[sum(n >= 2 for n in buyers.values()), len(buyers)],
        late=[sum(late.values()), len(late)],
        worst=worst,
        low_scores=scores,
    )


def prepare(src, raw, out):
    manifest = json.loads((src / "main/manifest.json").read_text())
    original = json.loads((src / "intro/manifest.json").read_text())
    for p in raw.glob("*.csv"):
        assert digest(p) == original["files"][str(p)]
    assert len(list(raw.glob("*.csv"))) == 9
    for variant in ("clean", "8", "1"):
        db = src / "fixtures" / f"{variant}.duckdb"
        assert digest(db) == manifest["files"][str(db)]
    result = controls(raw)
    with duckdb.connect(str(src / "fixtures/clean.duckdb"), read_only=True) as db:
        db.execute(
            """create temp view cohort as select *,order_delivered_customer_date::date>order_estimated_delivery_date::date late from orders where order_status='delivered' and order_purchase_timestamp>='2018-05-01' and order_purchase_timestamp<'2018-06-01'"""
        )
        db.execute(
            "create temp view may_orders as select * from cohort where month(order_purchase_timestamp)=5"
        )
        for month, n, g, f, p in db.execute(
            """select strftime(order_purchase_timestamp,'%Y-%m'),count(*),sum(g),sum(f),sum(p) from cohort left join (select order_id,sum(price::decimal(18,2)) g,sum(freight_value::decimal(18,2)) f from items group by 1) using(order_id) left join (select order_id,sum(payment_value::decimal(18,2)) p from payments group by 1) using(order_id) group by 1"""
        ).fetchall():
            assert [n, g, f, p] == [
                result[k][month] for k in ("orders", "goods", "freight", "paid")
            ]
        assert (
            list(
                db.execute(
                    "select count(*) filter(where n>=2),count(*) from (select customer_unique_id,count(*) n from may_orders join customers using(customer_id) group by 1)"
                ).fetchone()
            )
            == result["repeat"]
        )
        assert (
            list(db.execute("select sum(late),count(late) from may_orders").fetchone())
            == result["late"]
        )
        assert {
            k: [a, b]
            for k, a, b in db.execute(
                "select late,sum(bad),count(*) from may_orders join (select order_id,min(review_score)<=2 bad from reviews group by 1) using(order_id) where late is not null group by late"
            ).fetchall()
        } == result["low_scores"]
        assert {
            k: [a, b]
            for k, a, b in db.execute(
                """with codes as (select order_id,dense_rank() over(order by seller_id) s from items), one_seller as (select order_id,min(s) s from codes group by 1 having min(s)=max(s)) select s,sum(late) n,count(*) from may_orders join one_seller using(order_id) where late is not null group by s having count(*)>=30 qualify rank() over(order by sum(late) desc)=1"""
            ).fetchall()
        } == result["worst"]
    with (out / "controls.json").open("x") as f:
        json.dump(result, f, default=str)
    print(result)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
