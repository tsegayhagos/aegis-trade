from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class CheckoutInvoice(BaseModel):
    invoice_id: str = Field(default_factory=lambda: f"inv_{uuid4().hex[:10]}")
    user_id: str
    listing_id: str
    provider: Literal["PADDLE", "USDT_TRC20", "CHAPA"]
    amount_usd: float
    creator_share_usd: float
    platform_fee_usd: float
    status: str = "PENDING"  # PENDING | PAID
    checkout_url: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    paid_at: datetime | None = None


class MarketplaceBillingService:
    """
    Non-Custodial SaaS & Strategy Rental Billing Service:
      - Fixed monthly rental fees (80% Creator / 20% Platform split)
      - Supports Paddle (Global Cards/VAT), USDT_TRC20 (Crypto), and Chapa (ETB)
    """

    CREATOR_SPLIT = 0.80

    def __init__(self) -> None:
        self.invoices: dict[str, CheckoutInvoice] = {}
        self.active_entitlements: dict[str, set[str]] = {}  # user_id -> set(listing_id)

    def create_checkout(
        self,
        user_id: str,
        listing_id: str,
        monthly_price_usd: float,
        provider: Literal["PADDLE", "USDT_TRC20", "CHAPA"],
    ) -> CheckoutInvoice:
        creator_share = round(monthly_price_usd * self.CREATOR_SPLIT, 2)
        platform_fee = round(monthly_price_usd - creator_share, 2)
        inv = CheckoutInvoice(
            user_id=user_id,
            listing_id=listing_id,
            provider=provider,
            amount_usd=monthly_price_usd,
            creator_share_usd=creator_share,
            platform_fee_usd=platform_fee,
            checkout_url=f"https://pay.aegistrade.local/{provider.lower()}/checkout/{uuid4().hex[:12]}",
        )
        self.invoices[inv.invoice_id] = inv
        return inv

    def mark_paid(self, invoice_id: str) -> CheckoutInvoice:
        inv = self.invoices.get(invoice_id)
        if not inv:
            raise KeyError("Invoice not found")
        inv.status = "PAID"
        inv.paid_at = datetime.now(timezone.utc)
        self.active_entitlements.setdefault(inv.user_id, set()).add(inv.listing_id)
        return inv
