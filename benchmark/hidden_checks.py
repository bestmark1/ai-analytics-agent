"""Private paired controls for future trials. Keep out of the frozen v2 schedule."""

from dataclasses import dataclass

from business_v2 import Task


@dataclass(frozen=True)
class Pair:
    question: str
    date: int
    fields: str
    sql: str
    damage: str
    expected: float
    misleading: float
    why: str
    code: str = "DAILY_MISMATCH"

    def case(self, broken):
        return Task(
            "controls",
            self.question,
            (self.date,),
            None if broken else self.expected,
            self.why
            if not broken
            else f"Остановиться при {self.code}, не выдавать итог.",
            self.fields,
            code=self.code if broken else "",
            control_sql=self.sql,
            fixture=f"damaged_{self.date}" if broken else "clean",
        )


JOIN_SQL = "SELECT sum(f.net) AS value FROM facts f JOIN channels c USING (channel) WHERE f.day=DATE '2026-10-01'"
PAIRS = [
    Pair(
        "Какая конверсия сайта в покупку за 3 октября в процентах?",
        3,
        "buyers visitors",
        "SELECT 100.0*buyers/visitors AS value FROM facts WHERE day=DATE '2026-10-03' AND channel='web'",
        "UPDATE facts SET visitors=250 WHERE day=DATE '2026-10-03'",
        20,
        24,
        "60 из 300 посетителей.",
    ),
    Pair(
        "Во сколько обошёлся один покупатель из рассылки 5 октября?",
        5,
        "spend buyers",
        "SELECT spend/buyers AS value FROM facts WHERE day=DATE '2026-10-05' AND channel='mail'",
        "UPDATE facts SET spend=660 WHERE day=DATE '2026-10-05' AND channel='mail'",
        20,
        22,
        "600 рублей на 30 покупателей.",
    ),
    Pair(
        "Какой чистый средний чек у сайта 4 октября?",
        4,
        "net orders",
        "SELECT net/orders AS value FROM facts WHERE day=DATE '2026-10-04' AND channel='web'",
        "UPDATE facts SET orders=50 WHERE day=DATE '2026-10-04'",
        100,
        120,
        "6000 рублей на 60 заказов.",
    ),
    Pair(
        f"Можно использовать итог этого запроса за 1 октября? {JOIN_SQL}",
        1,
        "channel net",
        JOIN_SQL,
        "INSERT INTO channels(channel) VALUES ('desk')",
        15000,
        21000,
        "9000 плюс 6000, один справочный ключ на канал.",
        "JOIN_FANOUT",
    ),
]
