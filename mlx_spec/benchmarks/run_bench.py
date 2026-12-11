"""Reproducible Apple Silicon benchmark harness comparing plain mlx-lm vs mlx-spec."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Type

from pydantic import BaseModel

from ..engine import SpeculativeEngine
from ..proposers.suffix import SuffixCorpus, SuffixProposer


class LeaseAbstractSchema(BaseModel):
    tenant_name: str
    landlord_name: str
    property_address: str
    suite: str
    rentable_sqft: int
    commencement_date: str
    expiration_date: str
    year1_monthly_rent: float
    year2_monthly_rent: float
    year3_monthly_rent: float
    cam_cap_percent: float
    security_deposit: float
    renewal_notice_days: int


class InvoiceLineItem(BaseModel):
    sku: str
    description: str
    quantity: int
    unit_price: float
    line_total: float


class InvoiceExtractionSchema(BaseModel):
    invoice_number: str
    invoice_date: str
    due_date: str
    vendor_name: str
    customer_name: str
    subtotal: float
    tax_amount: float
    total_due: float
    line_items: list[InvoiceLineItem]


LEASE_DOCUMENT = """COMMERCIAL LEASE AGREEMENT
Property: 450 Market Street, Suite 1400, San Francisco, CA 94105
Landlord: Market Plaza Holdings LP
Tenant: Northstar Logistics LLC
Premises Area: 14,250 rentable square feet (RSF)
Term: Commencement Date January 15, 2024; Expiration Date January 15, 2029.

ARTICLE 4 — BASE RENT SCHEDULE
- Lease Year 1 (2024-01-15 to 2025-01-14): $59,400.00 per month ($712,800.00 annually)
- Lease Year 2 (2025-01-15 to 2026-01-14): $61,182.00 per month ($734,184.00 annually)
- Lease Year 3 (2026-01-15 to 2027-01-14): $64,125.00 per month ($769,500.00 annually) [Modified by Second Amendment]

ARTICLE 5 — OPERATING EXPENSES
Section 5.4: Controllable CAM charges shall not increase by more than 4.0% per calendar year on a non-cumulative basis.

ARTICLE 2 — SECURITY DEPOSIT
Tenant shall maintain an irrevocable standby Letter of Credit in the amount of $128,250.00.

ARTICLE 19 — OPTION TO RENEW
Tenant may renew for one five-year term by delivering written notice at least 180 days prior to the Expiration Date.
"""

INVOICE_DOCUMENT = """INVOICE #INV-2026-08491
Invoice Date: 2026-11-18
Payment Due: 2026-12-18
From: Meridian Precision Components Inc.
Bill To: Cobalt Robotics Corporation

LINE ITEMS:
1. SKU: MPC-4410 | High-Torque Harmonic Actuator Assembly | Qty: 12 | Unit: $485.00 | Total: $5,820.00
2. SKU: MPC-4418 | Carbon Fiber Wrist Housing CNC-Milled | Qty: 12 | Unit: $210.50 | Total: $2,526.00
3. SKU: MPC-5102 | Optical Absolute Encoder 20-bit Dual | Qty: 24 | Unit: $142.25 | Total: $3,414.00
4. SKU: MPC-6090 | Shielded Flex Harness 3m Industrial | Qty: 18 | Unit: $64.00 | Total: $1,152.00
5. SKU: MPC-7721 | Thermal Interface Pad Kit 12W/mK | Qty: 30 | Unit: $19.50 | Total: $585.00
6. SKU: MPC-8804 | Precision Calibration & Burn-in Test | Qty: 12 | Unit: $125.00 | Total: $1,500.00

Subtotal: $14,997.00
Sales Tax (8.625%): $1,293.49
Total Due: $16,290.49
"""

CODE_EDIT_PROMPT = """Refactor the following Python module to add type hints and a `timeout_seconds: float = 30.0` parameter to `fetch_document`, keeping all existing logic and docstrings intact. Return ONLY the complete updated Python code.

```python
import json
import urllib.request

class DocumentClient:
    \"\"\"Simple HTTP client for fetching structured documents from a local sidecar.\"\"\"

    def __init__(self, base_url, api_token=None):
        self.base_url = base_url.rstrip("/")
        self.api_token = api_token

    def _headers(self):
        headers = {"Accept": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        return headers

    def fetch_document(self, document_id, include_bboxes=True):
        \"\"\"Fetch parsed document payload and optional word-level bounding boxes.\"\"\"
        url = f"{self.base_url}/api/documents/{document_id}?bboxes={str(include_bboxes).lower()}"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Unexpected status {resp.status}")
            return json.loads(resp.read().decode("utf-8"))
```"""


@dataclass
class BenchCase:
    name: str
    messages: list[dict[str, str]]
    schema: Type[BaseModel] | None
    max_tokens: int


def build_cases() -> list[BenchCase]:
    lease_schema_str = json.dumps(LeaseAbstractSchema.model_json_schema(), indent=2)
    inv_schema_str = json.dumps(InvoiceExtractionSchema.model_json_schema(), indent=2)
    return [
        BenchCase(
            name="Lease JSON Extraction",
            messages=[
                {
                    "role": "system",
                    "content": f"Extract fields from the document as compact valid JSON matching this schema. Output JSON only.\n{lease_schema_str}",
                },
                {"role": "user", "content": LEASE_DOCUMENT},
            ],
            schema=LeaseAbstractSchema,
            max_tokens=320,
        ),
        BenchCase(
            name="Invoice Table JSON",
            messages=[
                {
                    "role": "system",
                    "content": f"Extract every field and all 6 line items as valid JSON matching this schema. Output JSON only.\n{inv_schema_str}",
                },
                {"role": "user", "content": INVOICE_DOCUMENT},
            ],
            schema=InvoiceExtractionSchema,
            max_tokens=512,
        ),
        BenchCase(
            name="Python Code Edit",
            messages=[
                {"role": "system", "content": "You are a precise Python engineer. Output only the updated code."},
                {"role": "user", "content": CODE_EDIT_PROMPT},
            ],
            schema=None,
            max_tokens=360,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark mlx-spec speculative decoding on Apple Silicon")
    parser.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    parser.add_argument("--max-draft", type=int, default=15)
    args = parser.parse_args()

    print(f"Loading MLX model: {args.model} ...")
    engine = SpeculativeEngine(args.model)
    cases = build_cases()

    # Warmup GPU kernels
    _ = engine.generate("Say hi.", max_tokens=8)

    rows: list[str] = []
    rows.append("| Task | Config | Tokens | Steps | Tok/Step | Gen tok/s | Wall (s) | Speedup | Exact Match |")
    rows.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")

    for case in cases:
        base = engine.generate(case.messages, proposer=None, max_tokens=case.max_tokens)
        base_tps = base.stats.generation_tps
        rows.append(
            f"| {case.name} | Plain mlx-lm | {base.stats.generated_tokens} | {base.stats.target_steps} "
            f"| {base.stats.tokens_per_step:.2f} | {base_tps:.1f} | {base.stats.decode_time_s:.2f}s | 1.00× | — |"
        )

        # 1. Cold single-doc SuffixProposer (adaptive Apple Silicon tile sizing, zero corpus)
        suf_cold = SuffixProposer(max_draft=args.max_draft, adaptive_draft_len=True)
        res_suf = engine.generate(
            case.messages, proposer=suf_cold, max_tokens=case.max_tokens, max_draft_tokens=args.max_draft
        )
        speedup_suf = res_suf.stats.generation_tps / max(1e-6, base_tps)
        match_suf = "✓" if res_suf.tokens == base.tokens else "≈"
        rows.append(
            f"| {case.name} | + SuffixProposer (cold) | {res_suf.stats.generated_tokens} | {res_suf.stats.target_steps} "
            f"| {res_suf.stats.tokens_per_step:.2f} | {res_suf.stats.generation_tps:.1f} "
            f"| {res_suf.stats.decode_time_s:.2f}s | **{speedup_suf:.2f}×** | {match_suf} |"
        )

        # 2. Cold SchemaFF + SuffixProposer (zero corpus)
        if case.schema is not None:
            suf_schema = SuffixProposer(max_draft=args.max_draft, adaptive_draft_len=True)
            res_both = engine.generate(
                case.messages,
                proposer=suf_schema,
                schema=case.schema,
                max_tokens=case.max_tokens,
                max_draft_tokens=args.max_draft,
            )
            speedup_both = res_both.stats.generation_tps / max(1e-6, base_tps)
            match_both = "✓" if res_both.tokens == base.tokens else "≈"
            rows.append(
                f"| {case.name} | + SchemaFF + Suffix (cold) | {res_both.stats.generated_tokens} | {res_both.stats.target_steps} "
                f"| {res_both.stats.tokens_per_step:.2f} | {res_both.stats.generation_tps:.1f} "
                f"| {res_both.stats.decode_time_s:.2f}s | **{speedup_both:.2f}×** | {match_both} |"
            )

            # 3. Warm Corpus simulation: a second similar document sharing the same JSON schema structure
            corpus = SuffixCorpus()
            corpus.add_sequence(base.tokens)
            suf_warm = SuffixProposer(max_draft=args.max_draft, adaptive_draft_len=True, corpus=corpus)
            res_warm = engine.generate(
                case.messages,
                proposer=suf_warm,
                schema=case.schema,
                max_tokens=case.max_tokens,
                max_draft_tokens=args.max_draft,
            )
            speedup_warm = res_warm.stats.generation_tps / max(1e-6, base_tps)
            match_warm = "✓" if res_warm.tokens == base.tokens else "≈"
            rows.append(
                f"| {case.name} | + SchemaFF + Suffix (warm corpus) | {res_warm.stats.generated_tokens} | {res_warm.stats.target_steps} "
                f"| {res_warm.stats.tokens_per_step:.2f} | {res_warm.stats.generation_tps:.1f} "
                f"| {res_warm.stats.decode_time_s:.2f}s | **{speedup_warm:.2f}×** | {match_warm} |"
            )

    print("\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
