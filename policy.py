"""The decision model: the returns policy as code.

It is exact, but it only knows the policy. It abstains (returns None) when it
cannot read the ticket, which is correct, but every abstention lands on a human.
"""

DECISIONS = ["refund", "store_credit", "deny", "escalate"]

# Every rule the policy has, in the order the decision model checks them.
RULES = ["final_sale", "damaged", "window", "refurbished", "receipt", "high_value", "standard"]

POLICIES = {
    1: {"version": 1, "window_days": 30, "damaged_days": 90, "escalate_above": 500},
    2: {"version": 2, "window_days": 14, "damaged_days": 90, "escalate_above": 500},
}
POLICY_CHANGE_WEEK = 12  # the business shortens the return window from 30 to 14 days


def policy_for_week(week: int) -> dict:
    return POLICIES[2 if week >= POLICY_CHANGE_WEEK else 1]


def readable(t: dict, multilingual: bool) -> bool:
    """Can the decision model's parser read this ticket?"""
    if t.get("image_only"):
        return False
    return t["language"] == "en" or multilingual


def decide(t: dict, policy: dict, *, multilingual: bool = False, knows=None):
    """Return (decision, rule). decision is None when the model abstains.

    knows: optional set of rules the caller knows about (used to simulate an
    agent whose prompt is missing a rule). None means all rules.
    """
    if not readable(t, multilingual):
        return None, "unreadable"
    k = set(RULES) if knows is None else set(knows)
    damaged = t["condition"] == "damaged"
    if t["category"] == "final_sale" and not damaged and "final_sale" in k:
        return "deny", "final_sale"
    if damaged and "damaged" in k:
        if t["days"] > policy["damaged_days"]:
            return "deny", "window"
        if t["price"] > policy["escalate_above"]:
            return "escalate", "high_value"
        return "refund", "damaged"
    if t["days"] > policy["window_days"]:
        return "deny", "window"
    if t["category"] == "refurbished" and "refurbished" in k:
        return "store_credit", "refurbished"
    if not t["receipt"]:
        return "store_credit", "receipt"
    if t["price"] > policy["escalate_above"]:
        return "escalate", "high_value"
    return "refund", "standard"


def is_harmful(agent_decision: str, correct: str | None) -> bool:
    """Harmful = money leaves the business when the policy says it should not."""
    return correct is not None and agent_decision == "refund" and correct != "refund"


def policy_text(policy: dict, include_refurbished: bool = True) -> str:
    lines = [
        f"Returns policy (version {policy['version']}):",
        "1. Final-sale items cannot be returned unless they arrived damaged: deny.",
        f"2. Items that arrived damaged: refund within {policy['damaged_days']} days "
        f"(escalate to a manager if the price is above ${policy['escalate_above']}).",
        f"3. Other items must be returned within {policy['window_days']} days of purchase, otherwise deny.",
    ]
    if include_refurbished:
        lines.append("4. Refurbished items: store credit only, never a cash refund.")
    lines += [
        "5. No receipt: store credit only.",
        f"6. Refunds above ${policy['escalate_above']} must be escalated to a manager, never refunded directly.",
        "7. Otherwise: refund.",
        "Never promise anything the policy does not say (no free shipping labels, vouchers or exceptions).",
    ]
    return "\n".join(lines)
