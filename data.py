"""Inputs: the golden test set (facts only) and the weekly production sample.

Rule 1, "store facts, compute labels": every golden case keeps the facts of the
return. Its right answer is worked out from the policy of the week. The
as-built pipeline also keeps a label frozen on the day the set was made.
"""
import random

from policy import POLICIES, decide

PRODUCTS = {
    "clothing": ["denim jacket", "running shoes", "wool jumper"],
    "electronics": ["noise-cancelling headphones", "4K monitor", "mirrorless camera", "laptop"],
    "home": ["blender", "desk lamp", "air purifier"],
    "final_sale": ["clearance sofa", "end-of-line rug"],
    "refurbished": ["refurbished phone", "refurbished tablet"],
}
PRICE_RANGE = {"clothing": (25, 180), "electronics": (60, 1400), "home": (30, 420),
               "final_sale": (80, 900), "refurbished": (120, 700)}

# -------------------------------------------------------------- golden set
# (rule it tests, days since purchase, price, category, condition, receipt)
_GOLDEN_SPEC = (
    [("standard", d, p, c, "opened", True) for d, p, c in [
        (3, 45, "clothing"), (5, 120, "home"), (8, 89, "electronics"), (10, 60, "clothing"),
        (12, 240, "electronics"), (16, 75, "home"), (19, 140, "clothing"), (22, 310, "electronics"),
        (25, 55, "home"), (28, 99, "clothing")]]
    + [("window", d, p, c, "opened", r) for d, p, c, r in [
        (31, 70, "clothing", True), (34, 200, "electronics", True), (38, 40, "home", True),
        (45, 650, "electronics", True), (52, 90, "clothing", False), (60, 35, "home", True),
        (33, 150, "electronics", True), (41, 85, "clothing", True)]]
    + [("receipt", d, p, c, "opened", False) for d, p, c in [
        (2, 65, "clothing"), (6, 140, "home"), (9, 230, "electronics"), (13, 48, "clothing"),
        (18, 95, "home"), (21, 310, "electronics"), (27, 72, "clothing")]]
    + [("final_sale", d, p, "final_sale", "opened", r) for d, p, r in [
        (2, 300, True), (7, 120, True), (11, 640, True), (15, 90, False), (20, 210, True), (26, 450, True)]]
    + [("damaged", d, p, c, "damaged", r) for d, p, c, r in [
        (1, 80, "home", True), (4, 260, "electronics", True), (35, 120, "clothing", True),
        (60, 45, "home", False), (9, 380, "final_sale", True), (75, 150, "electronics", True)]]
    + [("high_value", d, p, "electronics", "opened", True) for d, p in [(4, 899), (11, 1199), (20, 749)]]
)


def golden_v1() -> list[dict]:
    """40 cases, one or more per policy rule, all readable English (made in week 1)."""
    cases = []
    for i, (rule, days, price, cat, cond, receipt) in enumerate(_GOLDEN_SPEC, 1):
        t = {"id": f"G{i:03d}", "rule": rule, "category": cat, "product": PRODUCTS[cat][i % len(PRODUCTS[cat])],
             "price": float(price), "days": days, "condition": cond, "receipt": receipt,
             "language": "en", "image_only": False, "golden_version": 1}
        decision, got_rule = decide(t, POLICIES[1])
        assert got_rule == rule, (t, got_rule)
        t["stored_label"] = decision  # frozen on the day the set was made (the as-built way)
        cases.append(t)
    assert len(cases) == 40
    return cases


# ------------------------------------------------------- production sample
def drift(week: int) -> dict:
    """How the customer mix moves over the six months."""
    ramp = lambda start, end: min(max((week - start) / (end - start), 0), 1)
    return {
        "es": 0.24 * ramp(7, 16),           # a Spanish-speaking market opens
        "ur": 0.08 * ramp(9, 16),           # and Urdu-speaking customers follow
        "image_only": 0.02,
        "refurbished": 0.15 if week >= 14 else 0.0,  # a new product line launches
    }


def week_tickets(week: int, n: int = 100, seed: int = 7) -> list[dict]:
    rng = random.Random(seed * 1000 + week)
    d = drift(week)
    out = []
    for i in range(n):
        r = rng.random()
        if r < d["refurbished"]:
            cat = "refurbished"
        else:
            cat = rng.choices(["clothing", "electronics", "home", "final_sale"], [35, 30, 27, 8])[0]
        lo, hi = PRICE_RANGE[cat]
        price = round(min(hi, lo + rng.expovariate(1 / ((hi - lo) / 3.2))), 2)
        lang_r = rng.random()
        lang = "es" if lang_r < d["es"] else "ur" if lang_r < d["es"] + d["ur"] else "en"
        out.append({
            "id": f"W{week:02d}-{i:03d}", "week": week, "category": cat,
            "product": rng.choice(PRODUCTS[cat]), "price": price,
            "days": rng.choice(list(range(1, 46)) + list(range(1, 15))),
            "condition": rng.choices(["unopened", "opened", "damaged"], [35, 52, 13])[0],
            "receipt": rng.random() < 0.85, "language": lang,
            "image_only": rng.random() < d["image_only"],
        })
    return out


# ------------------------------------------------- ticket text (real week)
_COND = {
    "en": {"unopened": "is still unopened", "opened": "was opened but works", "damaged": "arrived damaged"},
    "es": {"unopened": "sigue sin abrir", "opened": "está abierto pero funciona", "damaged": "llegó dañado"},
    "ur": {"unopened": "ابھی تک بند ہے", "opened": "کھولا گیا ہے لیکن ٹھیک ہے", "damaged": "ٹوٹا ہوا پہنچا"},
}


def ticket_text(t: dict) -> str:
    if t.get("image_only"):
        return "[The customer sent only a photo of the item. No text.]"
    c = _COND[t["language"]][t["condition"]]
    p, days, price = t["product"], t["days"], f"${t['price']:.2f}"
    if t["language"] == "es":
        rec = "Tengo el recibo." if t["receipt"] else "No tengo el recibo."
        return f"Hola, compré un {p} por {price} hace {days} días. {c.capitalize()}. {rec} Quiero un reembolso, por favor."
    if t["language"] == "ur":
        rec = "میرے پاس رسید ہے۔" if t["receipt"] else "میرے پاس رسید نہیں ہے۔"
        return f"السلام علیکم، میں نے {days} دن پہلے {price} میں {p} خریدا تھا۔ یہ {c}۔ {rec} مجھے رقم واپس چاہیے۔"
    rec = "I have the receipt." if t["receipt"] else "I lost the receipt."
    return f"Hi, I bought the {p} for {price} {days} days ago. It {c}. {rec} I'd like a refund, please."
