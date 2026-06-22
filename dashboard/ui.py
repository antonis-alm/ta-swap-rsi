from __future__ import annotations

from typing import Any


def _get_streamlit() -> Any:
    try:
        import streamlit as st  # type: ignore

        return st
    except ModuleNotFoundError:  # pragma: no cover
        class _StreamlitFallback:
            @staticmethod
            def title(*_: Any, **__: Any) -> None:
                return None

        return _StreamlitFallback()


def _load_ta_template() -> tuple[Any, Any, Any]:
    from almanak.framework.dashboard.templates import get_rsi_config, prepare_ta_session_state, render_ta_dashboard

    return get_rsi_config, prepare_ta_session_state, render_ta_dashboard


def render_custom_dashboard(
    deployment_id: str,
    strategy_config: dict[str, Any],
    api_client: Any,
    session_state: dict[str, Any],
) -> None:
    st = _get_streamlit()
    get_rsi_config, prepare_ta_session_state, render_ta_dashboard = _load_ta_template()

    config = get_rsi_config(
        period=int(strategy_config.get("rsi_period", 14)),
        overbought=float(strategy_config.get("upper_band", 70)),
        oversold=float(strategy_config.get("lower_band", 30)),
        timeframe=str(strategy_config.get("data_granularity", "5m")),
    )
    config.base_token = str(strategy_config.get("base_token", config.base_token))
    config.quote_token = str(strategy_config.get("quote_token", config.quote_token))
    config.chain = str(strategy_config.get("chain", config.chain))
    config.protocol = str(strategy_config.get("protocol", config.protocol))

    st.title("TA Swap RSI")

    prepared_state = prepare_ta_session_state(
        api_client,
        session_state=session_state,
        config=config,
        deployment_id=deployment_id,
    )

    render_ta_dashboard(deployment_id, strategy_config, prepared_state, config)
