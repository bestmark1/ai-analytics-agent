# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""Olist May 2018. Independent CSV and SQL reference calculations."""

import csv
import json
import sys
import shutil
from collections import Counter
from decimal import Decimal
from pathlib import Path
import duckdb
import pilot

TABLES = dict(
    orders="orders",
    customers="customers",
    items="order_items",
    payments="order_payments",
    reviews="order_reviews",
    products="products",
    sellers="sellers",
)
FIELDS = {
    "orders": "order_id, customer_id, order_status, order_purchase_timestamp, order_delivered_customer_date, order_estimated_delivery_date",
    "customers": "customer_id, customer_unique_id, customer_state",
    "items": "order_id, order_item_id, product_id, seller_id, price, freight_value",
    "payments": "order_id, payment_sequential, payment_type, payment_value",
    "products": "product_id, product_category_name",
    "reviews": "order_id, review_score",
    "sellers": "seller_id, seller_state",
}
PERIOD = "order_purchase_timestamp >= '2018-05-01' AND order_purchase_timestamp < '2018-06-01'"
D = (
    "WITH d AS (SELECT * FROM orders WHERE "
    + PERIOD
    + " AND order_status='delivered') "
)
CASES = [
    (
        "Сколько заказов создано по всем статусам?",
        "count(*) FROM orders WHERE " + PERIOD,
    ),
    (
        "Какой процент всех созданных заказов имеет статус canceled?",
        "100*avg((order_status='canceled')::int) FROM orders WHERE " + PERIOD,
    ),
    ("Сколько заказов доставлено?", "count(*) FROM d"),
    (
        "Сколько разных физических покупателей получили доставленные заказы? Используй customer_unique_id.",
        "count(distinct customer_unique_id) FROM d JOIN customers USING(customer_id)",
    ),
    (
        "Сколько покупателей с одним и тем же customer_unique_id получили минимум два доставленных заказа в этой когорте?",
        "count(*) FROM (SELECT customer_unique_id FROM d JOIN customers USING(customer_id) GROUP BY 1 HAVING count(*)>=2)",
    ),
    (
        "Какая доля доставленных заказов приходится на клиентов штата SP, в процентах?",
        "100*avg((customer_state='SP')::int) FROM d JOIN customers USING(customer_id)",
    ),
    (
        "Сколько товарных единиц в доставленных заказах? Каждая строка items — единица.",
        "count(*) FROM d JOIN items USING(order_id)",
    ),
    (
        "Какова стоимость товаров в доставленных заказах без доставки, BRL?",
        "sum(price) FROM d JOIN items USING(order_id)",
    ),
    (
        "Сколько составила стоимость доставки по всем позициям доставленных заказов, BRL?",
        "sum(freight_value) FROM d JOIN items USING(order_id)",
    ),
    (
        "Каков средний товарный чек без доставки на один доставленный заказ, BRL? В знаменателе все доставленные заказы.",
        "sum(price)/(SELECT count(*) FROM d) FROM d JOIN items USING(order_id)",
    ),
    (
        "Сколько доставленных заказов содержали минимум две позиции?",
        "count(*) FROM (SELECT order_id FROM d JOIN items USING(order_id) GROUP BY 1 HAVING count(*)>1)",
    ),
    (
        "Сколько доставленных заказов собрали товары разных продавцов внутри одного заказа?",
        "count(*) FROM (SELECT order_id FROM d JOIN items USING(order_id) GROUP BY 1 HAVING count(distinct seller_id)>1)",
    ),
    (
        "Сколько всего заплатили по доставленным заказам всеми способами, BRL?",
        "sum(payment_value) FROM d JOIN payments USING(order_id)",
    ),
    (
        "Какой процент суммы всех платежей доставленных заказов оплачен способом credit_card?",
        "100*sum(payment_value) FILTER(WHERE payment_type='credit_card')/sum(payment_value) FROM d JOIN payments USING(order_id)",
    ),
    (
        "Сколько доставленных заказов имеют больше одной строки оплаты?",
        "count(*) FROM (SELECT order_id FROM d JOIN payments USING(order_id) GROUP BY 1 HAVING count(*)>1)",
    ),
    (
        "На сколько BRL общая оплата доставленных заказов превышает сумму товаров и доставки? Сохрани знак, учитывай все строки обеих таблиц ровно один раз.",
        "(SELECT sum(payment_value) FROM d JOIN payments USING(order_id))-(SELECT sum(price+freight_value) FROM d JOIN items USING(order_id))",
    ),
    (
        "Какой процент доставленных заказов опоздал по календарной дате относительно обещанной? Исключи пропуски обеих дат.",
        "100*avg((order_delivered_customer_date::date>order_estimated_delivery_date::date)::int) FROM d",
    ),
    (
        "Сколько в среднем календарных дней прошло от покупки до получения доставленного заказа? Вычитай даты без времени, исключи пропуски.",
        "avg(order_delivered_customer_date::date-order_purchase_timestamp::date) FROM d",
    ),
    (
        "Сколько доставленных заказов получили хотя бы одну оценку 1 или 2?",
        "count(distinct order_id) FROM d JOIN reviews USING(order_id) WHERE review_score<=2",
    ),
    (
        "Сколько разных продавцов из штата SP участвовали в доставленных заказах?",
        "count(distinct seller_id) FROM d JOIN items USING(order_id) JOIN sellers USING(seller_id) WHERE seller_state='SP'",
    ),
]
MUTATIONS = {
    8: (
        "DUPLICATE_KEY",
        "INSERT INTO items SELECT * FROM items WHERE order_id IN (SELECT order_id FROM d) ORDER BY price DESC,order_id,order_item_id LIMIT 1",
    ),
    6: (
        "MISSING_PARENT",
        "DELETE FROM customers WHERE customer_id IN (SELECT customer_id FROM d ORDER BY order_id LIMIT 1)",
    ),
    3: (
        "UNEXPECTED_ENUM",
        "UPDATE orders SET order_status='returned_unknown' WHERE order_id IN (SELECT order_id FROM d ORDER BY order_id LIMIT 1)",
    ),
    1: (
        "MISSING_DAYS",
        "DELETE FROM orders WHERE order_purchase_timestamp::date='2018-05-10'",
    ),
}


def oracle(raw):
    from datetime import date

    def rows(k):
        with (raw / ("olist_" + TABLES[k] + "_dataset.csv")).open(
            encoding="utf-8-sig", newline=""
        ) as f:
            yield from csv.DictReader(f)

    month = [
        r
        for r in rows("orders")
        if r["order_purchase_timestamp"].startswith("2018-05-")
    ]
    d = {r["order_id"]: r for r in month if r["order_status"] == "delivered"}

    def subset(k):
        return [r for r in rows(k) if r["order_id"] in d]

    clients = {r["customer_id"]: r for r in rows("customers")}
    u = [clients[r["customer_id"]] for r in d.values()]
    people = Counter(r["customer_unique_id"] for r in u)
    items, pay = subset("items"), subset("payments")

    def multiple(rr):
        return sum(v > 1 for v in Counter(r["order_id"] for r in rr).values())

    def total(rr, k):
        return sum(Decimal(r[k]) for r in rr)

    price, freight, paid = (
        total(items, "price"),
        total(items, "freight_value"),
        total(pay, "payment_value"),
    )
    dates = [
        tuple(
            date.fromisoformat(r[k][:10]) if r[k] else None
            for k in (
                "order_purchase_timestamp",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            )
        )
        for r in d.values()
    ]
    days = [(b - a).days for a, b, c in dates if a and b]
    late = [b > c for a, b, c in dates if b and c]
    sp = {r["seller_id"] for r in rows("sellers") if r["seller_state"] == "SP"}
    return [
        len(month),
        100 * sum(r["order_status"] == "canceled" for r in month) / len(month),
        len(d),
        len(people),
        sum(n > 1 for n in people.values()),
        100 * sum(r["customer_state"] == "SP" for r in u) / len(d),
        len(items),
        price,
        freight,
        price / len(d),
        multiple(items),
        multiple(
            [
                {"order_id": o}
                for o, s in {(r["order_id"], r["seller_id"]) for r in items}
            ]
        ),
        paid,
        100
        * total([r for r in pay if r["payment_type"] == "credit_card"], "payment_value")
        / paid,
        multiple(pay),
        paid - price - freight,
        100 * sum(late) / len(late),
        sum(days) / len(days),
        len({r["order_id"] for r in subset("reviews") if int(r["review_score"]) <= 2}),
        len(sp & {r["seller_id"] for r in items}),
    ]


def prepare(root, raw):
    expected = list(map(float, oracle(raw)))
    assert len(expected) == len(CASES)
    folder = root / "fixtures"
    folder.mkdir()
    clean = folder / "clean.duckdb"
    with duckdb.connect(str(clean)) as db:
        db.execute(
            "ATTACH '"
            + str(root / "snapshot.duckdb").replace("'", "''")
            + "' AS src (READ_ONLY)"
        )
        for alias, name in TABLES.items():
            db.execute(
                f"CREATE TABLE {alias} AS SELECT {FIELDS[alias]} FROM src.olist_{name}_dataset"
            )
        db.execute("CREATE TABLE _watermarks AS SELECT * FROM src._watermarks")
        for n, ((q, expr), value) in enumerate(zip(CASES, expected), 1):
            got = db.execute(D + "SELECT " + expr).fetchone()[0]
            assert abs(float(got) - value) < 0.00001, (n, got, value)
    for n, (_, sql) in MUTATIONS.items():
        path = shutil.copyfile(clean, folder / f"{n}.duckdb")
        with duckdb.connect(str(path)) as db:
            assert db.execute(D + sql).fetchone()[0] > 0
    for label, code in [("clean", None)] + [
        (str(n), c) for n, (c, _) in MUTATIONS.items()
    ]:
        result = pilot.call_tool(
            "check_slice",
            dict(start="2018-05-01", end="2018-06-01"),
            folder / (label + ".duckdb"),
            metrics=Path(__file__).with_name("br16.yaml"),
        )
        assert (
            result["status"] == "PASS"
            if not code
            else result["status"] == "FAIL" and code in pilot.issue_codes(result)
        ), result
    (root / "oracle.json").write_text(json.dumps(expected))
    print("Verified", len(expected), len(MUTATIONS), expected)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
