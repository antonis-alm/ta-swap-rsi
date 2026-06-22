from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from strategy import TASwapRSIStrategy


@pytest.fixture
def config() -> dict:
    return {
        "chain": "ethereum",
        "protocol": "uniswap_v3",
        "base_token": "WETH",
        "quote_token": "USDC",
        "data_granularity": "5m",
        "candle_seconds": 300,
        "rsi_period": 14,
        "upper_band": 55,
        "lower_band": 45,
        "startup_requires_first_valid_cross": True,
        "buy_weth_with_usdc_pct": 0.95,
        "usdc_idle_buffer_pct": 0.05,
        "sell_weth_pct": 1.0,
        "max_slippage_bps": 30,
        "max_price_impact_bps": 30,
        "cooldown_confirmed_candles": 1,
        "minimum_trade_quote_amount": "10",
        "minimum_base_trade_amount": "0.0001",
        "idle_dust_usd_threshold": "5",
        "force_action": "",
    }


@pytest.fixture
def strategy(config: dict) -> TASwapRSIStrategy:
    return TASwapRSIStrategy(
        config=config,
        chain="ethereum",
        wallet_address="0x" + "1" * 40,
    )


def _balance(amount: str, usd: str) -> SimpleNamespace:
    return SimpleNamespace(balance=Decimal(amount), balance_usd=Decimal(usd))


def _market(
    *,
    ts: datetime,
    rsi: str,
    base_amount: str = "0",
    base_usd: str = "0",
    quote_amount: str = "0",
    quote_usd: str = "0",
    price: str = "2500",
    price_impact_bps: int | None = None,
    raise_best_dex: Exception | None = None,
) -> MagicMock:
    market = MagicMock()
    market.timestamp = ts

    def balance_side(token: str):
        if token == "WETH":
            return _balance(base_amount, base_usd)
        if token == "USDC":
            return _balance(quote_amount, quote_usd)
        raise ValueError("unknown token")

    market.balance.side_effect = balance_side
    market.rsi.return_value = SimpleNamespace(value=Decimal(rsi))
    market.price.return_value = Decimal(price)

    if raise_best_dex is not None:
        market.best_dex_price.side_effect = raise_best_dex
    elif price_impact_bps is None:
        market.best_dex_price.return_value = SimpleNamespace(best_quote=None)
    else:
        market.best_dex_price.return_value = SimpleNamespace(
            best_quote=SimpleNamespace(price_impact_bps=price_impact_bps)
        )

    return market


def _swap_result(
    *,
    amount_in_decimal: str | None = None,
    amount_out_decimal: str | None = None,
    slippage_bps: int | None = None,
    fees_paid: int | None = None,
):
    swap_amounts = None
    if any(v is not None for v in (amount_in_decimal, amount_out_decimal, slippage_bps)):
        swap_amounts = SimpleNamespace(
            amount_in_decimal=Decimal(amount_in_decimal) if amount_in_decimal is not None else None,
            amount_out_decimal=Decimal(amount_out_decimal) if amount_out_decimal is not None else None,
            slippage_bps=slippage_bps,
        )

    result = SimpleNamespace(swap_amounts=swap_amounts)

    def get_extracted(key: str, default=None):
        if key == "fees_paid":
            return fees_paid if fees_paid is not None else default
        return default

    result.get_extracted = get_extracted
    return result


def _swap_intent(from_token: str, to_token: str) -> SimpleNamespace:
    return SimpleNamespace(intent_type=SimpleNamespace(value="SWAP"), from_token=from_token, to_token=to_token)


class TestDecideStateMachine:
    def test_startup_requires_fresh_cross(self, strategy: TASwapRSIStrategy):
        t0 = datetime(2026, 1, 1, 12, 5, tzinfo=UTC)
        market = _market(ts=t0, rsi="60", quote_amount="1000", quote_usd="1000")

        intent = strategy.decide(market)

        assert intent.intent_type.value == "HOLD"
        assert "Startup bootstrap" in intent.reason

    def test_buy_on_neutral_to_bullish_cross(self, strategy: TASwapRSIStrategy):
        t0 = datetime(2026, 1, 1, 12, 5, tzinfo=UTC)
        t1 = t0 + timedelta(minutes=5)

        strategy.decide(_market(ts=t0, rsi="50", quote_amount="1000", quote_usd="1000"))
        intent = strategy.decide(_market(ts=t1, rsi="56", quote_amount="1000", quote_usd="1000"))

        assert intent.intent_type.value == "SWAP"
        assert intent.from_token == "USDC"
        assert intent.to_token == "WETH"
        assert intent.protocol == "uniswap_v3"
        assert intent.max_slippage == Decimal("0.003")
        assert intent.max_price_impact == Decimal("0.003")

    def test_buy_on_first_bullish_while_holding_usdc(self, strategy: TASwapRSIStrategy):
        strategy.active_side = "usdc"
        strategy.startup_initialized = True
        strategy.previous_zone = "bearish"

        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)
        intent = strategy.decide(_market(ts=t1, rsi="56", quote_amount="1000", quote_usd="1000"))

        assert intent.intent_type.value == "SWAP"
        assert intent.from_token == "USDC"
        assert intent.to_token == "WETH"

    def test_sell_on_first_bearish_while_holding_weth(self, strategy: TASwapRSIStrategy):
        strategy.active_side = "weth"
        strategy.startup_initialized = True
        strategy.previous_zone = "bullish"

        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)
        intent = strategy.decide(_market(ts=t1, rsi="44", base_amount="1", base_usd="2500"))

        assert intent.intent_type.value == "SWAP"
        assert intent.from_token == "WETH"
        assert intent.to_token == "USDC"
        assert intent.amount == "all"

    def test_no_trade_without_fresh_side_aware_signal(self, strategy: TASwapRSIStrategy):
        strategy.startup_initialized = True
        strategy.previous_zone = "bullish"

        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)
        intent = strategy.decide(_market(ts=t1, rsi="58", quote_amount="1000", quote_usd="1000"))

        assert intent.intent_type.value == "HOLD"
        assert "No fresh side-aware signal" in intent.reason

    def test_no_buy_signal_while_holding_weth(self, strategy: TASwapRSIStrategy):
        strategy.active_side = "weth"
        strategy.startup_initialized = True
        strategy.previous_zone = "neutral"

        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)
        intent = strategy.decide(_market(ts=t1, rsi="56", quote_amount="1000", quote_usd="1000"))

        assert intent.intent_type.value == "HOLD"
        assert "No fresh side-aware signal" in intent.reason

    def test_no_sell_signal_while_holding_usdc(self, strategy: TASwapRSIStrategy):
        strategy.active_side = "usdc"
        strategy.startup_initialized = True
        strategy.previous_zone = "neutral"

        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)
        intent = strategy.decide(_market(ts=t1, rsi="44", base_amount="1", base_usd="2500"))

        assert intent.intent_type.value == "HOLD"
        assert "No fresh side-aware signal" in intent.reason

    def test_confirmed_candle_gate_blocks_same_candle(self, strategy: TASwapRSIStrategy):
        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)
        closed_id = strategy._closed_candle_id(t1)
        strategy.last_processed_candle_id = closed_id

        intent = strategy.decide(_market(ts=t1, rsi="56", quote_amount="1000", quote_usd="1000"))

        assert intent.intent_type.value == "HOLD"
        assert "confirmed 5m candle close" in intent.reason

    def test_cooldown_blocks_next_confirmed_candle(self, strategy: TASwapRSIStrategy):
        t0 = datetime(2026, 1, 1, 12, 5, tzinfo=UTC)
        strategy.cooldown_until_candle_id = strategy._closed_candle_id(t0)
        strategy.startup_initialized = True
        strategy.previous_zone = "neutral"

        intent = strategy.decide(_market(ts=t0, rsi="56", quote_amount="1000", quote_usd="1000"))

        assert intent.intent_type.value == "HOLD"
        assert "Cooldown active" in intent.reason

    def test_price_impact_guard_skips_swap(self, strategy: TASwapRSIStrategy):
        strategy.startup_initialized = True
        strategy.previous_zone = "neutral"

        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)
        intent = strategy.decide(
            _market(ts=t1, rsi="56", quote_amount="1000", quote_usd="1000", price_impact_bps=45)
        )

        assert intent.intent_type.value == "HOLD"
        assert "price impact" in intent.reason

    def test_price_impact_service_unavailable_uses_intent_guard(self, strategy: TASwapRSIStrategy):
        strategy.startup_initialized = True
        strategy.previous_zone = "neutral"

        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)
        intent = strategy.decide(
            _market(
                ts=t1,
                rsi="56",
                quote_amount="1000",
                quote_usd="1000",
                raise_best_dex=NotImplementedError(),
            )
        )

        assert intent.intent_type.value == "SWAP"
        assert intent.max_price_impact == Decimal("0.003")

    def test_force_action_buy_bypasses_signal(self, strategy: TASwapRSIStrategy):
        strategy.force_action = "buy"
        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)

        intent = strategy.decide(_market(ts=t1, rsi="20", quote_amount="1000", quote_usd="1000"))

        assert intent.intent_type.value == "SWAP"
        assert intent.from_token == "USDC"

    def test_force_action_sell_bypasses_signal(self, strategy: TASwapRSIStrategy):
        strategy.force_action = "sell"
        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)

        intent = strategy.decide(_market(ts=t1, rsi="80", base_amount="1", base_usd="2500"))

        assert intent.intent_type.value == "SWAP"
        assert intent.from_token == "WETH"

    def test_both_assets_start_choose_larger_usd(self, strategy: TASwapRSIStrategy):
        t0 = datetime(2026, 1, 1, 12, 5, tzinfo=UTC)

        strategy.decide(_market(ts=t0, rsi="50", base_amount="0.1", base_usd="250", quote_amount="1000", quote_usd="1000"))

        assert strategy.active_side == "usdc"

    def test_programming_error_propagates(self, strategy: TASwapRSIStrategy):
        strategy.startup_initialized = True
        strategy.previous_zone = "neutral"
        strategy._zone = lambda *_: (_ for _ in ()).throw(RuntimeError("bug"))
        t1 = datetime(2026, 1, 1, 12, 10, tzinfo=UTC)

        with pytest.raises(RuntimeError):
            strategy.decide(_market(ts=t1, rsi="56", quote_amount="1000", quote_usd="1000"))


class TestTelemetryAndPersistence:
    def test_on_intent_executed_buy_updates_entry_telemetry(self, strategy: TASwapRSIStrategy):
        strategy._mark_pending_signal(side="buy", rsi=Decimal("56"), price=Decimal("2500"), candle_id=100)

        strategy.on_intent_executed(
            _swap_intent("USDC", "WETH"),
            success=True,
            result=_swap_result(amount_in_decimal="950", slippage_bps=12, fees_paid=1000),
        )

        assert strategy.swaps_count == 1
        assert strategy.active_side == "weth"
        assert strategy.entry_price == Decimal("2500")
        assert strategy.entry_rsi == Decimal("56")
        assert strategy.entry_usdc_spent == Decimal("950")
        assert strategy.cooldown_until_candle_id == 101
        assert strategy.cumulative_slippage_bps == Decimal("12")
        assert strategy.cumulative_fees_paid_raw == Decimal("1000")

    def test_on_intent_executed_sell_closes_cycle(self, strategy: TASwapRSIStrategy):
        strategy.entry_usdc_spent = Decimal("900")
        strategy._mark_pending_signal(side="sell", rsi=Decimal("44"), price=Decimal("2600"), candle_id=101)

        strategy.on_intent_executed(
            _swap_intent("WETH", "USDC"),
            success=True,
            result=_swap_result(amount_out_decimal="980", slippage_bps=8),
        )

        assert strategy.active_side == "usdc"
        assert strategy.exit_price == Decimal("2600")
        assert strategy.exit_rsi == Decimal("44")
        assert strategy.last_cycle_realized_usdc_value == Decimal("980")
        assert strategy.last_cycle_realized_pnl_usdc == Decimal("80")
        assert strategy.entry_usdc_spent is None

    def test_persistent_state_round_trip(self, strategy: TASwapRSIStrategy, config: dict):
        strategy.startup_initialized = True
        strategy.previous_zone = "neutral"
        strategy.previous_rsi = Decimal("50")
        strategy.active_side = "weth"
        strategy.last_processed_candle_id = 10
        strategy.cooldown_until_candle_id = 11
        strategy.swaps_count = 2
        strategy.entry_price = Decimal("2400")
        strategy.exit_price = Decimal("2500")
        strategy.entry_rsi = Decimal("56")
        strategy.exit_rsi = Decimal("44")
        strategy.entry_usdc_spent = Decimal("900")
        strategy.last_cycle_realized_pnl_usdc = Decimal("50")
        strategy.last_cycle_realized_usdc_value = Decimal("950")
        strategy.cumulative_fees_paid_raw = Decimal("123")
        strategy.cumulative_slippage_bps = Decimal("20")

        state = strategy.get_persistent_state()

        fresh = TASwapRSIStrategy(config=config, chain="ethereum", wallet_address="0x" + "2" * 40)
        fresh.load_persistent_state(state)

        assert fresh.get_persistent_state() == state


class TestTeardown:
    def test_get_open_positions_reports_base_position(self, strategy: TASwapRSIStrategy):
        market = _market(
            ts=datetime(2026, 1, 1, 12, 10, tzinfo=UTC),
            rsi="50",
            base_amount="1",
            base_usd="2500",
            quote_amount="0",
            quote_usd="0",
        )
        strategy.create_market_snapshot = lambda: market

        summary = strategy.get_open_positions()

        assert len(summary.positions) == 1
        assert summary.positions[0].details["asset"] == "WETH"

    def test_generate_teardown_intents_soft(self, strategy: TASwapRSIStrategy):
        market = _market(
            ts=datetime(2026, 1, 1, 12, 10, tzinfo=UTC),
            rsi="50",
            base_amount="1",
            base_usd="2500",
        )

        intents = strategy.generate_teardown_intents(mode=None, market=market)

        assert len(intents) == 1
        assert intents[0].intent_type.value == "SWAP"
        assert intents[0].amount == "all"

    def test_generate_teardown_intents_empty_when_flat(self, strategy: TASwapRSIStrategy):
        market = _market(
            ts=datetime(2026, 1, 1, 12, 10, tzinfo=UTC),
            rsi="50",
            base_amount="0",
            base_usd="0",
        )

        intents = strategy.generate_teardown_intents(mode=None, market=market)

        assert intents == []
