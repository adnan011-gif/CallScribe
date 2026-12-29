#!/usr/bin/env python3
"""Generate >= 400 distinct CallScribe scenarios (10 calls each) for generalization.

Combines domain x problem x outcome(status) x next_step to eliminate the
42-scenario memorization bottleneck diagnosed in Step 1.

Uses the exact same free-tier Gemini 3.1 Flash-Lite generator, grounding rules,
no-personal-names validator, Hinglish check, OTP safety, safe ASR noise,
per-batch save/resume, and immediate daily-quota stop from scripts/generate_data.py.

NEVER reads or uses data/handwritten_test/.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import generate_data as gd  # noqa: E402

DEFAULT_OUTPUT = Path("data/generated/callscribe_diverse_4200.jsonl")
DEFAULT_MANIFEST = Path("configs/diverse_scenarios_420.json")

# 14 distinct problems per domain (70 problems total), each paired with 2 outcomes per status
# = 14 * 6 = 84 distinct scenarios per domain => 5 * 84 = 420 distinct scenarios x 10 calls = 4,200 calls!
DOMAIN_PROBLEMS: dict[str, list[tuple[str, bool, bool]]] = {
    "telecom": [
        ("International calling bar accidentally enabled", False, False),
        ("5G service not activating on compatible handset", False, True),
        ("eSIM QR activation email not arriving", False, True),
        ("Duplicate prepaid recharge deducted twice", True, True),
        ("SMS delivery failing for bank alerts only", False, True),
        ("Voice calls choppy inside basement/office", False, True),
        ("Caller tune service active without consent", True, False),
        ("Prepaid validity date shortened after plan switch", True, True),
        ("Postpaid paper bill not delivered by post", False, True),
        ("Lost phone urgent SIM suspension request", False, True),
        ("Family add-on member missing shared data quota", False, False),
        ("Outgoing calls restricted despite zero dues", True, True),
        ("Wi-Fi calling toggle missing after SIM upgrade", False, False),
        ("Corporate discount code dropped on renewal bill", True, True),
    ],
    "banking": [
        ("Mobile banking app login locked after wrong tries", False, False),
        ("Credit card reward points missing after purchase", True, True),
        ("IMPS transfer stuck in pending state", True, True),
        ("Standing instruction for rent failed unexpectedly", True, True),
        ("Contactless tap-to-pay disabled on new card", False, False),
        ("Passbook update printing wrong branch code", False, True),
        ("Debit card replacement envelope arrived empty", False, True),
        ("Savings account minimum balance penalty disputed", True, True),
        ("Joint account holder alert SMS going to wrong number", False, False),
        ("NEFT transfer returned without reason message", True, True),
        ("Auto-sweep FD premature closure query", True, True),
        ("Card annual fee waiver promised but charged", True, True),
        ("Personal loan foreclosure letter delay", True, True),
        ("Merchant EMI conversion not reflected on statement", True, True),
    ],
    "e-commerce": [
        ("Gift wrap and printed note missing from parcel", False, False),
        ("Warranty card missing inside appliance box", False, True),
        ("Express next-day delivery downgraded to standard", True, True),
        ("Item price dropped right after purchase", True, True),
        ("Loyalty coins expired earlier than advertised", True, True),
        ("Two separate orders merged and one item missing", True, True),
        ("Installation technician missed scheduled slot", False, True),
        ("Exchange pickup refused due to missing outer tag", False, True),
        ("Subscription box renewed after cancellation click", True, True),
        ("Store pickup order not ready at counter", False, True),
        ("Cash-on-delivery change dispute at doorstep", True, True),
        ("Perishable grocery item arrived spoiled", True, True),
        ("Digital voucher code already marked redeemed", True, True),
        ("Seller sent counterfeit-looking packaging", True, True),
    ],
    "broadband": [
        ("High ping latency spikes during evening gaming", False, True),
        ("IPv6 connectivity failing on smart TV", False, False),
        ("PPPoE authentication error after power outage", False, True),
        ("Billing address misspelled on monthly invoice", False, False),
        ("Bundled OTT app login shows expired plan", True, True),
        ("Ethernet LAN port 2 stopped detecting cable", False, True),
        ("Router blinking LOS red after storm", False, True),
        ("Security deposit refund pending after disconnection", True, True),
        ("Data cap usage meter showing abnormal spike", True, True),
        ("Mesh extender failing to pair with primary router", False, False),
        ("Parental control schedule blocking work websites", False, False),
        ("Upgrade speed tier still capped at old Mbps", True, True),
        ("Technician left extra wiring charges on bill", True, True),
        ("Static route setup needed for home office VPN", False, False),
    ],
    "insurance": [
        ("Grace period expiry warning received after payment", True, True),
        ("No-claim bonus percentage missing on renewal quote", True, True),
        ("Add-on zero-depreciation clause absent in schedule", True, True),
        ("Wrong vehicle registration number on motor policy", False, False),
        ("Hospital cashless desk not seeing policy in portal", True, True),
        ("Duplicate premium auto-debited via ECS", True, True),
        ("Family floater newborn addition inquiry", True, True),
        ("Health checkup voucher link broken in email", False, False),
        ("Policy revival medical test location query", False, True),
        ("Travel insurance trip-delay document checklist", True, True),
        ("Address proof update rejected due to blur scan", False, True),
        ("Claim intimation number SMS never arrived", False, True),
        ("Premium holiday eligibility question for life plan", True, False),
        ("Agent code transfer requested after branch closure", False, True),
    ],
}

OUTCOMES_BY_STATUS: dict[str, list[tuple[str, str, str]]] = {
    "Resolved": [
        (
            "the agent fixed the issue during the call by updating the relevant account setting, and the customer confirmed it is now working",
            "resolved live on the call with no further follow-up needed",
            "Positive",
        ),
        (
            "the agent resolved the issue during the call and sent a confirmation message, and the customer calmly accepted the outcome",
            "resolved live on the call with no further follow-up needed",
            "Neutral",
        ),
    ],
    "Pending": [
        (
            "the case remains open because the customer needs to submit the missing document or information through the mobile app, handled without transferring to another team",
            "open until the customer uploads the specific document or detail named in the call",
            "Neutral",
        ),
        (
            "the case remains open awaiting an overnight update, and the agent promised to check again tomorrow and call back without transferring to another team",
            "open until the agent checks back tomorrow and calls the customer",
            "Negative",
        ),
    ],
    "Escalated": [
        (
            "the agent created a ticket and handed the case over to the dedicated review team for further investigation",
            "handed over to the specific review team named in the call with their stated update timeline",
            "Negative",
        ),
        (
            "the agent created a ticket and passed the case to a senior team lead for manual approval",
            "handed over to the senior team named in the call with their stated follow-up timeline",
            "Neutral",
        ),
    ],
}


def build_diverse_scenarios() -> list[dict]:
    """Produce 420 unique scenarios (84 per domain) with balanced status/sentiment."""
    scenarios: list[dict] = []
    lengths = ("short", "medium", "long")
    idx = 0
    for domain in gd.DOMAINS:
        problems = DOMAIN_PROBLEMS[domain]
        for p_idx, (problem, needs_amt, needs_dt) in enumerate(problems):
            for status in ("Resolved", "Pending", "Escalated"):
                for o_idx, (outcome, next_step_hint, sentiment) in enumerate(OUTCOMES_BY_STATUS[status]):
                    idx += 1
                    sc_key = f"div_{domain[:3]}_{p_idx+1:02d}_{status[:3].lower()}_{o_idx+1}"
                    scenario_text = f"{problem}; {outcome}. {next_step_hint}"
                    scenarios.append(
                        {
                            "scenario_key": sc_key,
                            "domain": domain,
                            "problem": problem,
                            "call_status": status,
                            "customer_sentiment": sentiment,
                            "length_bucket": lengths[(idx - 1) % 3],
                            "scenario": scenario_text,
                            "needs_amount": needs_amt,
                            "needs_date": needs_dt,
                        }
                    )
    return scenarios


def build_diverse_specs(
    scenarios: Sequence[dict],
    calls_per_scenario: int = 10,
    batch_size: int = 10,
    rng_seed: int = 20261235,
) -> list[gd.CallSpec]:
    """Build 10 calls per scenario (4,200 total) with 30% EN / 30% HI / 40% Hinglish."""
    rng = random.Random(rng_seed)
    total = len(scenarios) * calls_per_scenario
    n_en = round(total * 0.30)
    n_hi = round(total * 0.30)
    n_hing = total - n_en - n_hi
    languages = ["english"] * n_en + ["hindi"] * n_hi + ["hinglish"] * n_hing
    rng.shuffle(languages)

    used_ids: set[str] = set()
    specs: list[gd.CallSpec] = []
    # Interleave across scenarios so even a partial quota-limited day hits ALL 420 scenarios!
    flat: list[dict] = []
    for round_i in range(calls_per_scenario):
        shuffled_sc = list(scenarios)
        rng.shuffle(shuffled_sc)
        flat.extend(shuffled_sc)

    for idx, sc in enumerate(flat, start=1):
        domain = sc["domain"]
        status = sc["call_status"]
        include_noise = (idx % 10) not in (3, 7, 9)  # 70% noisy
        use_full_fake_id = (idx % 2) == 1
        id_prefix, id_kind = gd.DOMAIN_ID_PREFIX[domain]
        primary_id = gd._make_unique_id(rng, used_ids, id_prefix if use_full_fake_id else None)
        ticket_id = gd._make_unique_id(rng, used_ids, "TKT") if status in ("Escalated", "Pending") else ""
        specs.append(
            gd.CallSpec(
                sample_id=f"dv_{idx:05d}",
                batch_id=(idx - 1) // batch_size + 1,
                domain=domain,
                language=languages[idx - 1],
                call_status=status,
                customer_sentiment=sc["customer_sentiment"],
                length_bucket=sc["length_bucket"],
                scenario=sc["scenario"],
                scenario_key=sc["scenario_key"],
                include_noise=include_noise,
                use_full_fake_id=use_full_fake_id,
                agent_name=rng.choice(gd.AGENT_NAME_POOL),
                customer_name=f"{rng.choice(gd.CUSTOMER_FIRST_NAMES)} {rng.choice(gd.CUSTOMER_LAST_NAMES)}",
                primary_id=primary_id,
                primary_id_kind=id_kind,
                ticket_id=ticket_id,
                amount_inr=rng.choice(gd.FAKE_AMOUNTS) if sc["needs_amount"] else None,
                event_date=rng.choice(gd.FAKE_DATES) if sc["needs_date"] else None,
            )
        )
    return specs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 420 diverse scenarios x 10 calls via free-tier Gemini.")
    parser.add_argument("--calls-per-scenario", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--min-interval-seconds", type=float, default=gd.DEFAULT_MIN_INTERVAL_SECONDS)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args(argv)

    scenarios = build_diverse_scenarios()
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(scenarios, indent=2) + "\n", encoding="utf-8")

    specs = build_diverse_specs(scenarios, calls_per_scenario=args.calls_per_scenario, batch_size=args.batch_size)
    print(
        f"Scenarios: {len(scenarios)} | Calls: {len(specs)} | Manifest: {args.manifest}\n"
        f"  Domains:    {dict(sorted(Counter(s.domain for s in specs).items()))}\n"
        f"  Languages:  {dict(sorted(Counter(s.language for s in specs).items()))}\n"
        f"  Statuses:   {dict(sorted(Counter(s.call_status for s in specs).items()))}\n"
        f"  Sentiments: {dict(sorted(Counter(s.customer_sentiment for s in specs).items()))}"
    )
    if args.manifest_only:
        return 0

    api_key = gd.resolve_api_key()
    if not api_key:
        print("FAIL: GEMINI_API_KEY not set in env or .env.", file=sys.stderr)
        return gd.EXIT_ERROR

    return gd.run_generation(
        specs=specs,
        output_path=args.output,
        api_key=api_key,
        batch_size=args.batch_size,
        min_interval_seconds=args.min_interval_seconds,
        max_workers=args.max_workers,
        max_calls=args.max_calls,
    )


if __name__ == "__main__":
    raise SystemExit(main())
