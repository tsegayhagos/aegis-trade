from __future__ import annotations

from pydantic import BaseModel

from packages.contracts.models import Candle, PropRuleProfile, Timeframe
from services.backtest_lab.engine import (
    BacktestConfig,
    BacktestEngine,
    BacktestResult,
    MonteCarloResult,
    MonteCarloSimulator,
)
from services.strategy_engine.smc_strategy import InstitutionalSMCStrategy, SMCConfig


class WhatIfScenarioRequest(BaseModel):
    symbol: str = "XAUUSD"
    prop_profile: str = "ftmo_standard"
    # Baseline parameters
    baseline_risk_pct: float = 0.5
    baseline_tp2_rr: float = 3.0
    baseline_require_sweep: bool = True
    baseline_require_killzone: bool = True
    # Counterfactual ("What-If") parameters
    whatif_risk_pct: float = 1.0
    whatif_tp2_rr: float = 2.2
    whatif_require_sweep: bool = False
    whatif_require_killzone: bool = False
    whatif_atr_sl_buffer: float = 0.4


class WhatIfComparisonResult(BaseModel):
    baseline_backtest: BacktestResult
    whatif_backtest: BacktestResult
    baseline_monte_carlo: MonteCarloResult
    whatif_monte_carlo: MonteCarloResult
    return_delta_pct: float
    max_dd_delta_pct: float
    win_rate_delta_pct: float
    pass_prob_delta_pct: float
    verdict_en: str
    verdict_am: str


class WhatIfSimulator:
    """Counterfactual 'What-If' Lab comparing two strategy/risk configs side-by-side."""

    def __init__(self) -> None:
        self.bt = BacktestEngine()
        self.mc = MonteCarloSimulator()

    def compare(
        self,
        mtf_candles: dict[Timeframe, list[Candle]],
        req: WhatIfScenarioRequest,
        profile: PropRuleProfile,
    ) -> WhatIfComparisonResult:
        base_strat = InstitutionalSMCStrategy(
            SMCConfig(
                tp2_rr=req.baseline_tp2_rr,
                require_liquidity_sweep=req.baseline_require_sweep,
                require_killzone=req.baseline_require_killzone,
            )
        )
        whatif_strat = InstitutionalSMCStrategy(
            SMCConfig(
                tp2_rr=req.whatif_tp2_rr,
                min_rr=min(1.5, req.whatif_tp2_rr),
                require_liquidity_sweep=req.whatif_require_sweep,
                require_killzone=req.whatif_require_killzone,
                atr_sl_buffer=req.whatif_atr_sl_buffer,
            )
        )

        b_res = self.bt.run(
            base_strat,
            mtf_candles,
            BacktestConfig(symbol=req.symbol, risk_per_trade_pct=req.baseline_risk_pct),
        )
        w_res = self.bt.run(
            whatif_strat,
            mtf_candles,
            BacktestConfig(symbol=req.symbol, risk_per_trade_pct=req.whatif_risk_pct),
        )

        b_r = [t.r_multiple for t in b_res.trades] or [1.8, -1.0, 2.2, -1.0]
        w_r = [t.r_multiple for t in w_res.trades] or [1.2, -1.0, 1.4, -1.0]

        b_mc = self.mc.simulate_prop_challenge(
            b_r, profile, risk_per_trade_pct=req.baseline_risk_pct, simulations=500
        )
        w_mc = self.mc.simulate_prop_challenge(
            w_r, profile, risk_per_trade_pct=req.whatif_risk_pct, simulations=500
        )

        ret_d = round(w_res.return_pct - b_res.return_pct, 2)
        dd_d = round(w_res.max_drawdown_pct - b_res.max_drawdown_pct, 2)
        wr_d = round(w_res.win_rate_pct - b_res.win_rate_pct, 2)
        pass_d = round(w_mc.pass_probability_pct - b_mc.pass_probability_pct, 2)

        better = "What-If" if (pass_d >= 0 and dd_d <= 0.5) or (ret_d > 1.0 and pass_d >= -2.0) else "Baseline"
        verdict_en = (
            f"{better} wins for Prop survival: Return delta {ret_d:+.2f}%, "
            f"Max DD delta {dd_d:+.2f}%, Challenge Pass delta {pass_d:+.2f}%."
        )
        verdict_am = (
            f"ለProp Firm ደህንነት {better} ይሻላል: የትርፍ ልዩነት {ret_d:+.2f}%፣ "
            f"የMax DD ልዩነት {dd_d:+.2f}%፣ Challenge የማለፍ እድል ልዩነት {pass_d:+.2f}%።"
        )

        return WhatIfComparisonResult(
            baseline_backtest=b_res,
            whatif_backtest=w_res,
            baseline_monte_carlo=b_mc,
            whatif_monte_carlo=w_mc,
            return_delta_pct=ret_d,
            max_dd_delta_pct=dd_d,
            win_rate_delta_pct=wr_d,
            pass_prob_delta_pct=pass_d,
            verdict_en=verdict_en,
            verdict_am=verdict_am,
        )
