
"""
Decision Engine
Predictive Digital Customer Intelligence Platform

Converts customer behaviour and model predictions
into explainable, rule-based business recommendations.
"""

import pandas as pd


def generate_recommendation(
    customer,
    purchase_intent_probability=None,
    conversion_probability=None,
    churn_probability=None,
):
    """
    Generate a business recommendation for one customer.

    Probabilities must be between 0 and 1.

    Churn probability represents the probability of
    no recorded activity during the next 30 days.
    """

    def valid_probability(value):
        if value is None:
            return None

        value = float(value)

        if not 0 <= value <= 1:
            raise ValueError(
                "Probabilities must be between 0 and 1."
            )

        return value

    purchase_prob = valid_probability(
        purchase_intent_probability
    )

    conversion_prob = valid_probability(
        conversion_probability
    )

    churn_prob = valid_probability(
        churn_probability
    )

    # Read customer behaviour.
    views = float(customer.get("num_views", 0) or 0)
    carts = float(customer.get("num_addtocart", 0) or 0)
    transactions = float(
        customer.get("num_transactions", 0) or 0
    )
    recency = float(customer.get("recency_days", 0) or 0)
    active_days = float(
        customer.get("active_days", 0) or 0
    )

    # Initialise recommendation.
    priority = "Low"
    action = "Personalized product discovery"
    reason = (
        "Customer activity does not currently indicate "
        "an urgent intervention."
    )
    intervention = (
        "Show relevant products based on browsing behaviour."
    )

    # Rule 1: High churn risk.
    if churn_prob is not None and churn_prob >= 0.70:
        priority = "High"
        action = "Customer retention campaign"
        reason = (
            "The model indicates a high probability of "
            "30-day inactivity."
        )
        intervention = (
            "Send a personalized re-engagement message "
            "and recommend relevant products."
        )

    # Rule 2: Strong purchase intent but no conversion.
    elif (
        purchase_prob is not None
        and purchase_prob >= 0.70
        and conversion_prob is not None
        and conversion_prob < 0.30
        and transactions == 0
    ):
        priority = "High"
        action = "Purchase conversion campaign"
        reason = (
            "Strong purchase intent is predicted, but "
            "conversion probability is comparatively low."
        )
        intervention = (
            "Send a cart reminder or offer assistance "
            "with the purchase."
        )

    # Rule 3: High conversion probability.
    elif (
        conversion_prob is not None
        and conversion_prob >= 0.70
    ):
        priority = "Medium"
        action = "Conversion follow-up"
        reason = (
            "The model indicates a high probability "
            "of conversion."
        )
        intervention = (
            "Provide a convenient checkout experience "
            "and relevant product information."
        )

    # Rule 4: Cart activity without completed purchase.
    elif carts > 0 and transactions == 0:
        priority = "Medium"
        action = "Cart abandonment recovery"
        reason = (
            "The customer added products to the cart "
            "but has no recorded transaction."
        )
        intervention = (
            "Send a reminder about the cart contents."
        )

    # Rule 5: High browsing activity.
    elif views >= 5 and carts == 0:
        priority = "Medium"
        action = "Product engagement campaign"
        reason = (
            "The customer has viewed several products "
            "without adding any to the cart."
        )
        intervention = (
            "Recommend similar products and provide "
            "useful product information."
        )

    # Rule 6: Recent inactivity.
    elif recency >= 14 and active_days > 0:
        priority = "Medium"
        action = "Customer re-engagement"
        reason = (
            "The customer has not been active recently."
        )
        intervention = (
            "Send a personalized reminder with relevant "
            "product recommendations."
        )

    return {
        "priority": priority,
        "recommended_action": action,
        "reason": reason,
        "suggested_intervention": intervention,
    }



def generate_bulk_recommendations(df):
    """
    Generate one business recommendation per customer.
    Safely replaces existing recommendation columns.
    """

    results = []

    for _, row in df.iterrows():

        recommendation = generate_recommendation(
            customer=row,
            purchase_intent_probability=row.get(
                "purchase_intent_probability"
            ),
            conversion_probability=row.get(
                "conversion_probability"
            ),
            churn_probability=row.get(
                "churn_probability"
            ),
        )

        results.append(recommendation)

    recommendation_df = pd.DataFrame(results)

    # Remove previously generated recommendation columns.
    recommendation_columns = [
        "priority",
        "recommended_action",
        "reason",
        "suggested_intervention"
    ]

    df = df.drop(
        columns=recommendation_columns,
        errors="ignore"
    )

    return pd.concat(
        [
            df.reset_index(drop=True),
            recommendation_df.reset_index(drop=True)
        ],
        axis=1
    )
