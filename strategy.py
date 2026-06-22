from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Optional

from almanak.framework.intents import Intent
from almanak.framework.market import MarketSnapshot
from almanak.framework.market.errors import (
    BalanceUnavailableError,
    PriceUnavailableError,
    RSIUnavailableError,
)
from almanak.framework.strategies import IntentStrategy, almanak_strategy


def _to_decimal(value: Any, default: str) -> Decimal:
    if value is None:
        return Decimal(default)
    return Decimal(str(value))


@almanak_strategy(
    name="t_a_swap_r_s_i",
    description="RSI 5m cross-from-neutral WETH/USDC swap strategy",
    version="1.0.0",
    author="Almanak",
    tags=["ta", "swap", "rsi", "uniswap_v3"],
    supported_chains=["ethereum"],
    supported_protocols=["uniswap_v3"],
    intent_types=["SWAP", "HOLD"],
    default_chain="ethereum",
    quote_asset="USD",
)
class TASwapRSIStrategy(IntentStrategy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.protocol = str(self.get_config("protocol", "uniswap_v3"))
        self.base_token = str(self.get_config("base_token", "WETH"))
        self.quote_token = str(self.get_config("quote_token", "USDC"))

        self.rsi_period = int(self.get_config("rsi_period", 14))
        self.rsi_timeframe = str(self.get_config("data_granularity", "5m"))
        self.lower_band = _to_decimal(self.get_config("lower_band", 45), "45")
        self.upper_band = _to_decimal(self.get_config("upper_band", 55), "55")

        self.candle_seconds = int(self.get_config("candle_seconds", 300))
        self.cooldown_confirmed_candles = int(self.get_config("cooldown_confirmed_candles", 1))
        self.startup_requires_first_valid_cross = bool(self.get_config("startup_requires_first_valid_cross", True))

        raw_buy_pct = _to_decimal(self.get_config("buy_weth_with_usdc_pct", "0.95"), "0.95")
        self.buy_weth_with_usdc_pct = raw_buy_pct / Decimal("100") if raw_buy_pct > 1 else raw_buy_pct
        raw_buffer_pct = _to_decimal(self.get_config("usdc_idle_buffer_pct", "0.05"), "0.05")
        self.usdc_idle_buffer_pct = raw_buffer_pct / Decimal("100") if raw_buffer_pct > 1 else raw_buffer_pct
        raw_sell_pct = _to_decimal(self.get_config("sell_weth_pct", "1"), "1")
        self.sell_weth_pct = raw_sell_pct / Decimal("100") if raw_sell_pct > 1 else raw_sell_pct

        self.max_slippage_bps = int(self.get_config("max_slippage_bps", 30))
        self.max_price_impact_bps = int(self.get_config("max_price_impact_bps", 30))
        self.max_slippage = Decimal(str(self.max_slippage_bps)) / Decimal("10000")
        self.max_price_impact = Decimal(str(self.max_price_impact_bps)) / Decimal("10000")

        self.minimum_trade_quote_amount = _to_decimal(self.get_config("minimum_trade_quote_amount", "10"), "10")
        self.minimum_base_trade_amount = _to_decimal(self.get_config("minimum_base_trade_amount", "0.0001"), "0.0001")
        self.idle_dust_usd_threshold = _to_decimal(self.get_config("idle_dust_usd_threshold", "5"), "5")
        self.force_action = str(self.get_config("force_action", "") or "").strip().lower()

        self.startup_initialized = False
        self.previous_zone: str | None = None
        self.previous_rsi: Decimal | None = None
        self.active_side: str | None = None
        self.last_processed_candle_id: int | None = None
        self.cooldown_until_candle_id: int | None = None

        self.swaps_count = 0
        self.entry_price: Decimal | None = None
        self.exit_price: Decimal | None = None
        self.entry_rsi: Decimal | None = None
        self.exit_rsi: Decimal | None = None
        self.entry_usdc_spent: Decimal | None = None
        self.last_cycle_realized_pnl_usdc: Decimal | None = None
        self.last_cycle_realized_usdc_value: Decimal | None = None
        self.cumulative_fees_paid_raw = Decimal("0")
        self.cumulative_slippage_bps = Decimal("0")

        self._pending_signal_price: Decimal | None = None
        self._pending_signal_rsi: Decimal | None = None
        self._pending_signal_side: str | None = None
        self._pending_signal_candle_id: int | None = None

    def decide(self, market: MarketSnapshot) -> Optional[Intent]:
        if self.force_action:
            return self._forced_intent(market)

        now = market.timestamp
        closed_candle_id = self._closed_candle_id(now)
        if self.last_processed_candle_id is not None and closed_candle_id <= self.last_processed_candle_id:
            return Intent.hold(reason="Waiting for next confirmed 5m candle close")

        try:
            quote_balance = market.balance(self.quote_token)
            base_balance = market.balance(self.base_token)
        except (ValueError, BalanceUnavailableError):
            return Intent.hold(reason="Balance data unavailable")

        self._resolve_active_side(base_balance.balance_usd, quote_balance.balance_usd)

        try:
            rsi_data = market.rsi(self.base_token, period=self.rsi_period, timeframe=self.rsi_timeframe)
            current_rsi = Decimal(str(rsi_data.value))
        except (ValueError, RSIUnavailableError):
            return Intent.hold(reason="RSI data unavailable")

        current_zone = self._zone(current_rsi)

        if not self.startup_initialized:
            self.startup_initialized = True
            self.previous_zone = current_zone
            self.previous_rsi = current_rsi
            self.last_processed_candle_id = closed_candle_id
            if self.startup_requires_first_valid_cross:
                return Intent.hold(reason="Startup bootstrap complete; waiting for fresh cross")

        if self.cooldown_until_candle_id is not None and closed_candle_id <= self.cooldown_until_candle_id:
            self.previous_zone = current_zone
            self.previous_rsi = current_rsi
            self.last_processed_candle_id = closed_candle_id
            return Intent.hold(reason="Cooldown active for one confirmed candle")

        buy_cross = self.previous_zone == "neutral" and current_zone == "bullish"
        sell_cross = self.previous_zone == "neutral" and current_zone == "bearish"

        if not buy_cross and not sell_cross:
            self.previous_zone = current_zone
            self.previous_rsi = current_rsi
            self.last_processed_candle_id = closed_candle_id
            return Intent.hold(reason=f"No fresh cross; RSI zone={current_zone}")

        if buy_cross:
            if self.active_side == "weth":
                self.previous_zone = current_zone
                self.previous_rsi = current_rsi
                self.last_processed_candle_id = closed_candle_id
                return Intent.hold(reason="Buy blocked: already holding WETH")
            quote_to_spend = quote_balance.balance * self.buy_weth_with_usdc_pct
            if quote_to_spend < self.minimum_trade_quote_amount:
                self.previous_zone = current_zone
                self.previous_rsi = current_rsi
                self.last_processed_candle_id = closed_candle_id
                return Intent.hold(reason="Buy blocked: insufficient USDC after buffer")
            impact = self._estimate_price_impact_bps(market, self.quote_token, self.base_token, quote_to_spend)
            if impact is not None and impact > self.max_price_impact_bps:
                self.previous_zone = current_zone
                self.previous_rsi = current_rsi
                self.last_processed_candle_id = closed_candle_id
                return Intent.hold(reason=f"Buy skipped: estimated price impact {impact} bps exceeds limit")
            base_price = self._safe_price(market)
            self._mark_pending_signal(
                side="buy",
                rsi=current_rsi,
                price=base_price,
                candle_id=closed_candle_id,
            )
            self.previous_zone = current_zone
            self.previous_rsi = current_rsi
            self.last_processed_candle_id = closed_candle_id
            return Intent.swap(
                from_token=self.quote_token,
                to_token=self.base_token,
                amount=quote_to_spend,
                max_slippage=self.max_slippage,
                max_price_impact=self.max_price_impact,
                protocol=self.protocol,
            )

        if self.active_side == "usdc":
            self.previous_zone = current_zone
            self.previous_rsi = current_rsi
            self.last_processed_candle_id = closed_candle_id
            return Intent.hold(reason="Sell blocked: already holding USDC")

        sell_amount = base_balance.balance if self.sell_weth_pct >= Decimal("1") else base_balance.balance * self.sell_weth_pct
        if sell_amount < self.minimum_base_trade_amount:
            self.previous_zone = current_zone
            self.previous_rsi = current_rsi
            self.last_processed_candle_id = closed_candle_id
            return Intent.hold(reason="Sell blocked: insufficient WETH balance")
        impact = self._estimate_price_impact_bps(market, self.base_token, self.quote_token, sell_amount)
        if impact is not None and impact > self.max_price_impact_bps:
            self.previous_zone = current_zone
            self.previous_rsi = current_rsi
            self.last_processed_candle_id = closed_candle_id
            return Intent.hold(reason=f"Sell skipped: estimated price impact {impact} bps exceeds limit")

        base_price = self._safe_price(market)
        self._mark_pending_signal(
            side="sell",
            rsi=current_rsi,
            price=base_price,
            candle_id=closed_candle_id,
        )
        self.previous_zone = current_zone
        self.previous_rsi = current_rsi
        self.last_processed_candle_id = closed_candle_id
        return Intent.swap(
            from_token=self.base_token,
            to_token=self.quote_token,
            amount="all" if self.sell_weth_pct >= Decimal("1") else sell_amount,
            max_slippage=self.max_slippage,
            max_price_impact=self.max_price_impact,
            protocol=self.protocol,
        )

    def _forced_intent(self, market: MarketSnapshot) -> Intent:
        try:
            quote_balance = market.balance(self.quote_token)
            base_balance = market.balance(self.base_token)
        except (ValueError, BalanceUnavailableError):
            return Intent.hold(reason="Force action blocked: balances unavailable")

        if self.force_action == "buy":
            quote_to_spend = quote_balance.balance * self.buy_weth_with_usdc_pct
            if quote_to_spend < self.minimum_trade_quote_amount:
                return Intent.hold(reason="Force buy blocked: insufficient USDC")
            self._mark_pending_signal(side="buy", rsi=None, price=self._safe_price(market), candle_id=self._closed_candle_id(market.timestamp))
            return Intent.swap(
                from_token=self.quote_token,
                to_token=self.base_token,
                amount=quote_to_spend,
                max_slippage=self.max_slippage,
                max_price_impact=self.max_price_impact,
                protocol=self.protocol,
            )

        if self.force_action == "sell":
            sell_amount = base_balance.balance if self.sell_weth_pct >= Decimal("1") else base_balance.balance * self.sell_weth_pct
            if sell_amount < self.minimum_base_trade_amount:
                return Intent.hold(reason="Force sell blocked: insufficient WETH")
            self._mark_pending_signal(side="sell", rsi=None, price=self._safe_price(market), candle_id=self._closed_candle_id(market.timestamp))
            return Intent.swap(
                from_token=self.base_token,
                to_token=self.quote_token,
                amount="all" if self.sell_weth_pct >= Decimal("1") else sell_amount,
                max_slippage=self.max_slippage,
                max_price_impact=self.max_price_impact,
                protocol=self.protocol,
            )

        return Intent.hold(reason=f"Unsupported force_action: {self.force_action}")

    def _estimate_price_impact_bps(
        self,
        market: MarketSnapshot,
        token_in: str,
        token_out: str,
        amount: Decimal,
    ) -> int | None:
        try:
            result = market.best_dex_price(token_in=token_in, token_out=token_out, amount=amount, dexs=[self.protocol])
        except NotImplementedError:
            return None
        except (ValueError, TypeError, AttributeError):
            return None

        quote = getattr(result, "best_quote", None)
        if quote is None:
            return None
        price_impact_bps = getattr(quote, "price_impact_bps", None)
        if price_impact_bps is None:
            return None
        try:
            return int(price_impact_bps)
        except (TypeError, ValueError):
            return None

    def _safe_price(self, market: MarketSnapshot) -> Decimal | None:
        try:
            return Decimal(str(market.price(self.base_token)))
        except (ValueError, PriceUnavailableError):
            return None

    def _resolve_active_side(self, base_usd: Decimal, quote_usd: Decimal) -> None:
        if self.active_side is not None:
            return
        base_active = base_usd > self.idle_dust_usd_threshold
        quote_active = quote_usd > self.idle_dust_usd_threshold
        if base_active and quote_active:
            self.active_side = "weth" if base_usd > quote_usd else "usdc"
        elif base_active:
            self.active_side = "weth"
        else:
            self.active_side = "usdc"

    def _zone(self, rsi: Decimal) -> str:
        if rsi > self.upper_band:
            return "bullish"
        if rsi < self.lower_band:
            return "bearish"
        return "neutral"

    def _closed_candle_id(self, ts: datetime) -> int:
        epoch_seconds = int(ts.timestamp())
        return max(0, (epoch_seconds // self.candle_seconds) - 1)

    def _mark_pending_signal(self, side: str, rsi: Decimal | None, price: Decimal | None, candle_id: int) -> None:
        self._pending_signal_side = side
        self._pending_signal_rsi = rsi
        self._pending_signal_price = price
        self._pending_signal_candle_id = candle_id

    def on_intent_executed(self, intent: Any, success: bool, result: Any) -> None:
        if not success:
            return
        if getattr(getattr(intent, "intent_type", None), "value", None) != "SWAP":
            return

        self.swaps_count += 1
        self.cooldown_until_candle_id = (
            None
            if self._pending_signal_candle_id is None
            else self._pending_signal_candle_id + self.cooldown_confirmed_candles
        )

        swap_amounts = getattr(result, "swap_amounts", None)
        slippage_bps = getattr(swap_amounts, "slippage_bps", None) if swap_amounts is not None else None
        if slippage_bps is not None:
            self.cumulative_slippage_bps += Decimal(str(slippage_bps))

        fees_paid = result.get_extracted("fees_paid", default=None) if hasattr(result, "get_extracted") else None
        if fees_paid is not None:
            self.cumulative_fees_paid_raw += Decimal(str(fees_paid))

        side = self._pending_signal_side
        if side == "buy":
            self.active_side = "weth"
            self.entry_price = self._pending_signal_price
            self.entry_rsi = self._pending_signal_rsi
            if swap_amounts is not None and getattr(swap_amounts, "amount_in_decimal", None) is not None:
                self.entry_usdc_spent = Decimal(str(swap_amounts.amount_in_decimal))
        elif side == "sell":
            self.active_side = "usdc"
            self.exit_price = self._pending_signal_price
            self.exit_rsi = self._pending_signal_rsi
            if swap_amounts is not None and getattr(swap_amounts, "amount_out_decimal", None) is not None:
                usdc_received = Decimal(str(swap_amounts.amount_out_decimal))
                self.last_cycle_realized_usdc_value = usdc_received
                if self.entry_usdc_spent is not None:
                    self.last_cycle_realized_pnl_usdc = usdc_received - self.entry_usdc_spent
                self.entry_usdc_spent = None

        self._pending_signal_side = None
        self._pending_signal_rsi = None
        self._pending_signal_price = None
        self._pending_signal_candle_id = None

    def get_status(self) -> dict[str, Any]:
        return {
            "strategy": "t_a_swap_r_s_i",
            "chain": self.chain,
            "active_side": self.active_side,
            "last_processed_candle_id": self.last_processed_candle_id,
            "cooldown_until_candle_id": self.cooldown_until_candle_id,
            "telemetry": {
                "swaps_count": self.swaps_count,
                "entry_price": str(self.entry_price) if self.entry_price is not None else None,
                "exit_price": str(self.exit_price) if self.exit_price is not None else None,
                "entry_rsi": str(self.entry_rsi) if self.entry_rsi is not None else None,
                "exit_rsi": str(self.exit_rsi) if self.exit_rsi is not None else None,
                "cumulative_fees_paid_raw": str(self.cumulative_fees_paid_raw),
                "cumulative_slippage_bps": str(self.cumulative_slippage_bps),
                "last_cycle_realized_pnl_usdc": (
                    str(self.last_cycle_realized_pnl_usdc) if self.last_cycle_realized_pnl_usdc is not None else None
                ),
                "last_cycle_realized_usdc_value": (
                    str(self.last_cycle_realized_usdc_value) if self.last_cycle_realized_usdc_value is not None else None
                ),
            },
        }

    def get_persistent_state(self) -> dict[str, Any]:
        return {
            "startup_initialized": self.startup_initialized,
            "previous_zone": self.previous_zone,
            "previous_rsi": str(self.previous_rsi) if self.previous_rsi is not None else None,
            "active_side": self.active_side,
            "last_processed_candle_id": self.last_processed_candle_id,
            "cooldown_until_candle_id": self.cooldown_until_candle_id,
            "swaps_count": self.swaps_count,
            "entry_price": str(self.entry_price) if self.entry_price is not None else None,
            "exit_price": str(self.exit_price) if self.exit_price is not None else None,
            "entry_rsi": str(self.entry_rsi) if self.entry_rsi is not None else None,
            "exit_rsi": str(self.exit_rsi) if self.exit_rsi is not None else None,
            "entry_usdc_spent": str(self.entry_usdc_spent) if self.entry_usdc_spent is not None else None,
            "last_cycle_realized_pnl_usdc": (
                str(self.last_cycle_realized_pnl_usdc) if self.last_cycle_realized_pnl_usdc is not None else None
            ),
            "last_cycle_realized_usdc_value": (
                str(self.last_cycle_realized_usdc_value) if self.last_cycle_realized_usdc_value is not None else None
            ),
            "cumulative_fees_paid_raw": str(self.cumulative_fees_paid_raw),
            "cumulative_slippage_bps": str(self.cumulative_slippage_bps),
        }

    def load_persistent_state(self, state: dict[str, Any]) -> None:
        self.startup_initialized = bool(state.get("startup_initialized", False))
        self.previous_zone = state.get("previous_zone")
        self.previous_rsi = _to_decimal(state.get("previous_rsi"), "0") if state.get("previous_rsi") is not None else None
        self.active_side = state.get("active_side")
        self.last_processed_candle_id = state.get("last_processed_candle_id")
        self.cooldown_until_candle_id = state.get("cooldown_until_candle_id")
        self.swaps_count = int(state.get("swaps_count", 0))
        self.entry_price = _to_decimal(state.get("entry_price"), "0") if state.get("entry_price") is not None else None
        self.exit_price = _to_decimal(state.get("exit_price"), "0") if state.get("exit_price") is not None else None
        self.entry_rsi = _to_decimal(state.get("entry_rsi"), "0") if state.get("entry_rsi") is not None else None
        self.exit_rsi = _to_decimal(state.get("exit_rsi"), "0") if state.get("exit_rsi") is not None else None
        self.entry_usdc_spent = (
            _to_decimal(state.get("entry_usdc_spent"), "0") if state.get("entry_usdc_spent") is not None else None
        )
        self.last_cycle_realized_pnl_usdc = (
            _to_decimal(state.get("last_cycle_realized_pnl_usdc"), "0")
            if state.get("last_cycle_realized_pnl_usdc") is not None
            else None
        )
        self.last_cycle_realized_usdc_value = (
            _to_decimal(state.get("last_cycle_realized_usdc_value"), "0")
            if state.get("last_cycle_realized_usdc_value") is not None
            else None
        )
        self.cumulative_fees_paid_raw = _to_decimal(state.get("cumulative_fees_paid_raw"), "0")
        self.cumulative_slippage_bps = _to_decimal(state.get("cumulative_slippage_bps"), "0")

    def get_open_positions(self):
        from almanak.framework.teardown import PositionInfo, PositionType, TeardownPositionSummary

        market = self.create_market_snapshot()
        try:
            base_balance = market.balance(self.base_token)
        except (ValueError, BalanceUnavailableError):
            base_balance = None

        positions: list[PositionInfo] = []
        if base_balance is not None and base_balance.balance > self.minimum_base_trade_amount:
            positions.append(
                PositionInfo(
                    position_type=PositionType.TOKEN,
                    position_id=f"{self.base_token.lower()}-spot",
                    chain=self.chain,
                    protocol=self.protocol,
                    value_usd=Decimal(str(base_balance.balance_usd)),
                    details={"asset": self.base_token, "quote": self.quote_token},
                )
            )

        return TeardownPositionSummary(
            deployment_id=self.deployment_id or self.STRATEGY_NAME,
            timestamp=datetime.now(UTC),
            positions=positions,
        )

    def generate_teardown_intents(self, mode=None, market=None) -> list[Intent]:
        from almanak.framework.teardown import TeardownMode

        snapshot = market or self.create_market_snapshot()
        try:
            base_balance = snapshot.balance(self.base_token)
        except (ValueError, BalanceUnavailableError):
            return []

        if base_balance.balance <= self.minimum_base_trade_amount:
            return []

        max_slippage = Decimal("0.03") if mode == TeardownMode.HARD else self.max_slippage
        return [
            Intent.swap(
                from_token=self.base_token,
                to_token=self.quote_token,
                amount="all",
                max_slippage=max_slippage,
                max_price_impact=self.max_price_impact,
                protocol=self.protocol,
            )
        ]
