from __future__ import annotations

import math
from pydantic import BaseModel, Field


class BanditDecision(BaseModel):
    strategy_id: str
    regime: str
    selected_risk_pct: float
    ucb_score: float
    arm_pulls: int
    mean_reward: float
    explanation_en: str
    explanation_am: str


class ContextualBanditAllocator:
    """
    Reinforcement Learning (Contextual Upper-Confidence-Bound / UCB1) Risk & Strategy Allocator.
    Learns optimal risk sizing (0.25%, 0.50%, 0.75%, 1.00%) per (strategy_id, market_regime)
    while penalizing drawdown volatility to protect Prop Firm accounts.
    """

    RISK_ARMS: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)

    def __init__(self, exploration_c: float = 0.65) -> None:
        self.exploration_c = exploration_c
        # Key: (strategy_id, regime, risk_arm) -> {"pulls": int, "reward_sum": float}
        self._stats: dict[tuple[str, str, float], dict[str, float]] = {}
        self._seed_priors()

    def _seed_priors(self) -> None:
        """Warm-start safe institutional priors so Day-1 decisions stay disciplined."""
        priors = {
            ("smc_institutional_v1", "TRENDING_EXPANSION", 0.50): (6, 4.4),
            ("smc_institutional_v1", "TRENDING_EXPANSION", 0.75): (5, 3.9),
            ("smc_institutional_v1", "CLEAN_RANGE", 0.50): (4, 2.2),
            ("smc_institutional_v1", "CHOPPY_LOW_EDGE", 0.25): (5, 1.4),
            ("smc_institutional_v1", "HIGH_VOL_NEWS_SHOCK", 0.25): (4, 0.6),
            ("session_breakout_v1", "TRENDING_EXPANSION", 0.50): (4, 2.6),
            ("session_breakout_v1", "CLEAN_RANGE", 0.25): (4, 0.9),
        }
        for key, (pulls, rew) in priors.items():
            self._stats[key] = {"pulls": float(pulls), "reward_sum": float(rew)}

    def recommend_risk(
        self,
        strategy_id: str,
        regime: str,
        max_allowed_risk_pct: float = 1.0,
        daily_drawdown_pct: float = 0.0,
        soft_daily_lock_pct: float = 3.2,
    ) -> BanditDecision:
        # Cap candidate arms safely below prop headroom
        headroom_ratio = max(0.2, 1.0 - (daily_drawdown_pct / max(soft_daily_lock_pct, 0.5)))
        allowed_arms = [
            r for r in self.RISK_ARMS if r <= max_allowed_risk_pct and r <= max(0.25, headroom_ratio)
        ] or [0.25]

        total_pulls = sum(
            self._stats.get((strategy_id, regime, arm), {"pulls": 1.0})["pulls"]
            for arm in allowed_arms
        )

        best_arm = allowed_arms[0]
        best_ucb = -1e9
        best_pulls = 0
        best_mean = 0.0

        for arm in allowed_arms:
            st = self._stats.get((strategy_id, regime, arm), {"pulls": 1.0, "reward_sum": 0.35})
            pulls = st["pulls"]
            mean_r = st["reward_sum"] / pulls
            # Prop safety penalty for high-risk arms during choppy/shock regimes
            regime_penalty = 0.25 * arm if regime in ("CHOPPY_LOW_EDGE", "HIGH_VOL_NEWS_SHOCK") else 0.0
            ucb = mean_r + self.exploration_c * math.sqrt(math.log(total_pulls + 1.0) / pulls) - regime_penalty
            if ucb > best_ucb:
                best_ucb = ucb
                best_arm = arm
                best_pulls = int(pulls)
                best_mean = mean_r

        exp_en = (
            f"RL Bandit selected {best_arm}% risk for {strategy_id} in {regime} "
            f"(UCB={best_ucb:.2f}, mean_reward={best_mean:.2f} over {best_pulls} pulls)."
        )
        exp_am = (
            f"RL Bandit ለ{strategy_id} በ{regime} ገበያ {best_arm}% Risk መረጠ "
            f"(UCB={best_ucb:.2f}፣ አማካይ ውጤት={best_mean:.2f} ከ{best_pulls} ሙከራዎች)።"
        )
        return BanditDecision(
            strategy_id=strategy_id,
            regime=regime,
            selected_risk_pct=best_arm,
            ucb_score=round(best_ucb, 3),
            arm_pulls=best_pulls,
            mean_reward=round(best_mean, 3),
            explanation_en=exp_en,
            explanation_am=exp_am,
        )

    def update_reward(
        self,
        strategy_id: str,
        regime: str,
        risk_pct: float,
        realized_r: float,
        drawdown_breach_penalty: float = 0.0,
    ) -> dict[str, float]:
        """Online reinforcement update from realized closed trade outcome."""
        nearest_arm = min(self.RISK_ARMS, key=lambda a: abs(a - risk_pct))
        key = (strategy_id, regime, nearest_arm)
        st = self._stats.setdefault(key, {"pulls": 0.0, "reward_sum": 0.0})
        # Reward combines realized R adjusted by risk scale minus drawdown penalty
        reward = (realized_r * (nearest_arm / 0.5)) - drawdown_breach_penalty
        st["pulls"] += 1.0
        st["reward_sum"] += reward
        return {
            "arm": nearest_arm,
            "pulls": st["pulls"],
            "mean_reward": round(st["reward_sum"] / st["pulls"], 3),
        }

    def snapshot(self) -> list[dict]:
        return [
            {
                "strategy_id": k[0],
                "regime": k[1],
                "risk_arm_pct": k[2],
                "pulls": int(v["pulls"]),
                "mean_reward": round(v["reward_sum"] / max(v["pulls"], 1.0), 3),
            }
            for k, v in sorted(self._stats.items())
        ]
