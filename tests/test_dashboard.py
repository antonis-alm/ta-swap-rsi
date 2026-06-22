from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from dashboard.ui import render_custom_dashboard


def test_dashboard_module_imports():
    from dashboard import ui

    assert callable(ui.render_custom_dashboard)


@patch("dashboard.ui._load_ta_template")
@patch("dashboard.ui._get_streamlit")
def test_render_custom_dashboard_builds_rsi_template_config(
    mock_get_streamlit: MagicMock,
    mock_load_template: MagicMock,
):
    mock_st = MagicMock()
    mock_get_streamlit.return_value = mock_st

    def _get_rsi_config(period: int, overbought: float, oversold: float, timeframe: str):
        return SimpleNamespace(
            indicator_name="RSI",
            indicator_period=period,
            upper_threshold=overbought,
            lower_threshold=oversold,
            timeframe=timeframe,
            base_token="WETH",
            quote_token="USDC",
            chain="ethereum",
            protocol="uniswap_v3",
        )

    mock_prepare = MagicMock(return_value={"indicator": "ok"})
    mock_render = MagicMock()
    mock_load_template.return_value = (_get_rsi_config, mock_prepare, mock_render)

    strategy_config = {
        "rsi_period": 14,
        "upper_band": 55,
        "lower_band": 45,
        "data_granularity": "5m",
        "base_token": "WETH",
        "quote_token": "USDC",
        "chain": "ethereum",
        "protocol": "uniswap_v3",
    }
    session_state = {"active_side": "usdc"}

    render_custom_dashboard(
        deployment_id="dep-123",
        strategy_config=strategy_config,
        api_client=MagicMock(),
        session_state=session_state,
    )

    mock_st.title.assert_called_once_with("TA Swap RSI")
    mock_prepare.assert_called_once()

    _, prepare_kwargs = mock_prepare.call_args
    assert prepare_kwargs["session_state"] == session_state
    assert prepare_kwargs["deployment_id"] == "dep-123"

    cfg = prepare_kwargs["config"]
    assert cfg.indicator_name == "RSI"
    assert cfg.indicator_period == 14
    assert cfg.upper_threshold == 55
    assert cfg.lower_threshold == 45
    assert cfg.timeframe == "5m"
    assert cfg.base_token == "WETH"
    assert cfg.quote_token == "USDC"
    assert cfg.chain == "ethereum"
    assert cfg.protocol == "uniswap_v3"

    mock_render.assert_called_once_with("dep-123", strategy_config, {"indicator": "ok"}, cfg)
