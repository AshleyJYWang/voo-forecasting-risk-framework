"""
Investment policy utilities.

This module is intentionally pure:
- No notebook globals
- No dependency on old Step 6 / Step 7 DataFrames
- All data must be passed in as function arguments
"""

import pandas as pd

from voo_forecast.reporting import fmt_pct, fmt_money


def classify_drawdown(drawdown):
    """
    Human-readable drawdown category.
    """

    if drawdown >= -0.03:
        return "near highs / normal noise"
    if drawdown >= -0.05:
        return "minor pullback"
    if drawdown >= -0.10:
        return "pullback"
    if drawdown >= -0.20:
        return "correction"
    if drawdown >= -0.30:
        return "bear market"

    return "major bear market"


def classify_policy_zone(
    expected_24m_return,
    prob_negative_24m,
    prob_drawdown20_24m,
    current_drawdown,
    above_10m_ma,
    vix,
):
    """
    Policy zones:
    - GREEN: continue plan, extra buying allowed only by rules
    - YELLOW: continue monthly, avoid chasing
    - ORANGE: only scheduled DCA
    - RED: no extra lump sum; reassess liquidity and horizon
    """

    score = 0

    # Expected return
    if expected_24m_return >= 0.15:
        score += 2
    elif expected_24m_return >= 0.05:
        score += 1
    else:
        score -= 2

    # Negative return probability
    if prob_negative_24m <= 0.15:
        score += 2
    elif prob_negative_24m <= 0.25:
        score += 1
    else:
        score -= 2

    # Drawdown risk
    if prob_drawdown20_24m <= 0.20:
        score += 1
    elif prob_drawdown20_24m <= 0.35:
        score += 0
    else:
        score -= 2

    # Trend
    if above_10m_ma:
        score += 1
    else:
        score -= 1

    # VIX
    if vix < 20:
        score += 1
    elif vix < 30:
        score += 0
    else:
        score -= 2

    # Deep current drawdowns can improve forward return, but only if horizon is long.
    if current_drawdown <= -0.20:
        score += 1
    elif current_drawdown <= -0.10:
        score += 0

    if score >= 5:
        return "GREEN", score
    if score >= 2:
        return "YELLOW", score
    if score >= -1:
        return "ORANGE", score

    return "RED", score


def action_from_policy_zone(zone):
    """
    Translate policy zone into action text.
    """

    if zone == "GREEN":
        return (
            "Continue monthly VOO buying. Extra lump sum is allowed only through "
            "drawdown-based deployment rules."
        )

    if zone == "YELLOW":
        return (
            "Continue monthly VOO buying. Do not chase with extra lump sum unless VOO "
            "is in a defined pullback/correction zone."
        )

    if zone == "ORANGE":
        return (
            "Continue only scheduled monthly buying. Avoid extra lump sum. Reassess if "
            "trend, volatility, or drawdown risk improves."
        )

    return (
        "Do not add extra lump sum. Only continue automatic investing if this is "
        "long-term money and personal cash reserve is secure."
    )


def build_policy_dashboard(
    latest_voo_price,
    current_drawdown,
    above_10m_ma,
    vix,
    expected_12m_return,
    expected_24m_return,
    prob_negative_24m,
    prob_account_below,
    prob_drawdown20_24m,
):
    """
    Build policy dashboard table.
    """

    policy_zone, policy_score = classify_policy_zone(
        expected_24m_return=expected_24m_return,
        prob_negative_24m=prob_negative_24m,
        prob_drawdown20_24m=prob_drawdown20_24m,
        current_drawdown=current_drawdown,
        above_10m_ma=above_10m_ma,
        vix=vix,
    )

    policy_action = action_from_policy_zone(policy_zone)

    rows = [
        {
            "category": "market",
            "metric": "Latest VOO price",
            "value": latest_voo_price,
            "formatted_value": fmt_money(latest_voo_price),
            "interpretation": "Current ETF price used by the model.",
        },
        {
            "category": "market",
            "metric": "Current drawdown from 12m high",
            "value": current_drawdown,
            "formatted_value": fmt_pct(current_drawdown),
            "interpretation": classify_drawdown(current_drawdown),
        },
        {
            "category": "market",
            "metric": "Above 10-month moving average",
            "value": int(above_10m_ma),
            "formatted_value": str(bool(above_10m_ma)),
            "interpretation": "Positive trend" if above_10m_ma else "Negative trend",
        },
        {
            "category": "market",
            "metric": "VIX",
            "value": vix,
            "formatted_value": f"{vix:.1f}",
            "interpretation": "Low/normal volatility" if vix < 20 else "Elevated volatility",
        },
        {
            "category": "forecast",
            "metric": "Expected 12m return",
            "value": expected_12m_return,
            "formatted_value": fmt_pct(expected_12m_return),
            "interpretation": "Final model estimate.",
        },
        {
            "category": "forecast",
            "metric": "Expected 24m return",
            "value": expected_24m_return,
            "formatted_value": fmt_pct(expected_24m_return),
            "interpretation": "Final model estimate.",
        },
        {
            "category": "risk",
            "metric": "Probability 24m return is negative",
            "value": prob_negative_24m,
            "formatted_value": fmt_pct(prob_negative_24m),
            "interpretation": "Final downside probability estimate.",
        },
        {
            "category": "risk",
            "metric": "Probability account ends below contributions",
            "value": prob_account_below,
            "formatted_value": fmt_pct(prob_account_below),
            "interpretation": "Monte Carlo estimate for the actual contribution plan.",
        },
        {
            "category": "risk",
            "metric": "Probability -20% VOO drawdown within 24m",
            "value": prob_drawdown20_24m,
            "formatted_value": fmt_pct(prob_drawdown20_24m),
            "interpretation": "Monte Carlo drawdown-risk estimate.",
        },
        {
            "category": "policy",
            "metric": "Policy zone",
            "value": policy_score,
            "formatted_value": policy_zone,
            "interpretation": policy_action,
        },
    ]

    return pd.DataFrame(rows)


def build_policy_recommendations(
    monthly_contribution,
    policy_zone,
    policy_score,
    current_drawdown,
    prob_negative_24m,
    prob_drawdown20_24m,
    prob_drawdown30_24m,
):
    """
    Build policy recommendation table.
    """

    recommendations = []

    recommendations.append(
        {
            "rule_id": "R1",
            "rule_name": "Scheduled monthly contribution",
            "condition": "Always evaluate first",
            "recommendation": (
                f"Continue ${monthly_contribution:.0f}/month into VOO if this is "
                "long-term money and emergency cash is separate."
            ),
            "status": "ACTIVE",
            "reason": (
                "Monthly buying is more robust than trying to perfectly time entries."
            ),
        }
    )

    if policy_zone in ["GREEN", "YELLOW"]:
        extra_status = "ALLOWED_WITH_RULES"
        extra_recommendation = (
            "Extra lump sum is allowed only through drawdown-based deployment rules. "
            "Do not chase new highs with extra cash."
        )
    else:
        extra_status = "AVOID"
        extra_recommendation = (
            "Avoid extra lump sum until policy zone improves."
        )

    recommendations.append(
        {
            "rule_id": "R2",
            "rule_name": "Extra lump sum",
            "condition": f"Policy zone = {policy_zone}",
            "recommendation": extra_recommendation,
            "status": extra_status,
            "reason": (
                f"Policy score = {policy_score}. "
                f"Current drawdown = {fmt_pct(current_drawdown)}."
            ),
        }
    )

    recommendations.append(
        {
            "rule_id": "R3",
            "rule_name": "Panic selling rule",
            "condition": "VOO has a large drawdown",
            "recommendation": (
                "Do not sell solely because of drawdown. Re-check whether original "
                "time horizon and cash needs changed."
            ),
            "status": "STANDING_RULE",
            "reason": (
                "Large drawdowns can occur even when the final long-term result is positive."
            ),
        }
    )

    recommendations.append(
        {
            "rule_id": "R4",
            "rule_name": "Pause rule",
            "condition": "Emergency fund, job/income, or near-term cash need changes",
            "recommendation": (
                "Pause new contributions only for personal cash-flow reasons, not "
                "because VOO had a normal red month."
            ),
            "status": "STANDING_RULE",
            "reason": (
                "VOO volatility is expected. Personal liquidity constraints are the real reason to stop."
            ),
        }
    )

    risk_status = "NORMAL"
    risk_recommendation = (
        "No special risk action beyond scheduled monthly contribution."
    )

    if prob_drawdown20_24m >= 0.30 or prob_negative_24m >= 0.25:
        risk_status = "ELEVATED"
        risk_recommendation = (
            "Continue scheduled DCA, but avoid extra lump sum and keep more cash reserve."
        )

    if prob_drawdown30_24m >= 0.15:
        risk_status = "HIGH_TAIL_RISK"
        risk_recommendation = (
            "Avoid extra lump sum. Only continue if long-term horizon remains intact."
        )

    recommendations.append(
        {
            "rule_id": "R5",
            "rule_name": "Risk reassessment",
            "condition": "Drawdown and negative-return probabilities",
            "recommendation": risk_recommendation,
            "status": risk_status,
            "reason": (
                f"24m negative probability = {fmt_pct(prob_negative_24m)}, "
                f"24m -20% drawdown probability = {fmt_pct(prob_drawdown20_24m)}, "
                f"24m -30% drawdown probability = {fmt_pct(prob_drawdown30_24m)}."
            ),
        }
    )

    return pd.DataFrame(recommendations)


def build_cash_deployment_plan(
    current_drawdown,
    crash_cash_available=0.0,
):
    """
    Build rule-based crash-cash deployment table.
    """

    drawdown_levels = [
        {
            "drawdown_trigger": -0.05,
            "deploy_fraction_of_crash_cash": 0.10,
            "label": "-5% pullback",
        },
        {
            "drawdown_trigger": -0.10,
            "deploy_fraction_of_crash_cash": 0.20,
            "label": "-10% correction",
        },
        {
            "drawdown_trigger": -0.15,
            "deploy_fraction_of_crash_cash": 0.25,
            "label": "-15% correction",
        },
        {
            "drawdown_trigger": -0.20,
            "deploy_fraction_of_crash_cash": 0.25,
            "label": "-20% bear market",
        },
        {
            "drawdown_trigger": -0.30,
            "deploy_fraction_of_crash_cash": 0.20,
            "label": "-30% major bear",
        },
    ]

    rows = []
    cumulative_deployed = 0.0

    for level in drawdown_levels:
        deploy_amount = (
            crash_cash_available * level["deploy_fraction_of_crash_cash"]
        )

        cumulative_deployed += deploy_amount

        remaining_cash = crash_cash_available - cumulative_deployed

        trigger = level["drawdown_trigger"]
        trigger_status = "TRIGGERED" if current_drawdown <= trigger else "NOT_TRIGGERED"

        rows.append(
            {
                "drawdown_label": level["label"],
                "drawdown_trigger": trigger,
                "drawdown_trigger_pct": fmt_pct(trigger),
                "deploy_fraction_of_crash_cash": level["deploy_fraction_of_crash_cash"],
                "deploy_amount": deploy_amount,
                "deploy_amount_fmt": fmt_money(deploy_amount),
                "cumulative_deployed": cumulative_deployed,
                "cumulative_deployed_fmt": fmt_money(cumulative_deployed),
                "remaining_cash_after_trigger": remaining_cash,
                "remaining_cash_after_trigger_fmt": fmt_money(remaining_cash),
                "current_drawdown": current_drawdown,
                "current_drawdown_pct": fmt_pct(current_drawdown),
                "trigger_status": trigger_status,
            }
        )

    return pd.DataFrame(rows)


def build_investment_policy_statement(
    latest_date,
    latest_voo_price,
    expected_12m_return,
    expected_24m_return,
    prob_negative_24m,
    prob_account_below,
    prob_drawdown20_24m,
    monthly_contribution,
    policy_zone,
    policy_score,
    policy_action,
):
    """
    Build human-readable investment policy statement.
    """

    lines = [
        "VOO Investment Policy Statement",
        "",
        f"Latest model date: {latest_date}",
        f"Latest VOO price: ${latest_voo_price:,.2f}",
        "",
        "Core strategy:",
        f"- Invest ${monthly_contribution:.0f} per month into VOO.",
        "- Treat VOO as long-term U.S. large-cap equity exposure, not a savings account.",
        "- Do not react to normal daily or weekly volatility.",
        "",
        "Current model view:",
        f"- Expected 12-month return: {fmt_pct(expected_12m_return)}",
        f"- Expected 24-month return: {fmt_pct(expected_24m_return)}",
        f"- Probability 24-month VOO return is negative: {fmt_pct(prob_negative_24m)}",
        f"- Probability account ends below total contributions after 24 months: {fmt_pct(prob_account_below)}",
        f"- Probability of -20% VOO drawdown during 24 months: {fmt_pct(prob_drawdown20_24m)}",
        "",
        "Current policy zone:",
        f"- Zone: {policy_zone}",
        f"- Score: {policy_score}",
        f"- Action: {policy_action}",
        "",
        "Rules:",
        "1. Continue scheduled monthly buying unless personal cash needs change.",
        "2. Do not sell because of normal drawdowns.",
        "3. Extra lump sum buying must follow drawdown-based deployment rules.",
        "4. If VOO falls -10%, -20%, or -30%, update the model and compare the new forecast to this policy.",
        "5. If the investment horizon becomes less than 2 years, reduce equity risk instead of relying on the model.",
        "",
        "Model limitations:",
        "- Historical analogs are not guarantees.",
        "- The model is useful for discipline and risk awareness, not precise prediction.",
        "- Personal liquidity matters more than the model forecast.",
    ]

    return "\n".join(lines)