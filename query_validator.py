import pandas as pd


SUPPORTED_INTENTS = {
    # --- Existing intents (preserved for backward compatibility) ---
    "total_quantity",
    "yearly_sales",
    "monthly_sales",
    "daily_sales",
    "top_customers",
    "customer_count",
    "new_customers",
    "rope_type_sales",
    "rope_size_sales",
    "state_sales",
    # --- New intents — General sales ---
    "total_orders",
    "average_quantity_per_order",
    "sales_comparison",
    "yearly_order_count",
    "highest_quantity_year",
    # --- New intents — Monthly and daily sales ---
    "best_sales_month",
    "worst_sales_month",
    "monthly_order_count",
    "average_monthly_sales",
    "monthly_trend",
    # --- New intents — Customer analytics ---
    "customer_orders",
    "customer_quantity",
    "lowest_quantity_customer",
    "top_customer_orders",
    # --- New intents — Product analytics ---
    "colour_sales",
    "top_rope_type",
    "top_rope_size",
    "top_colour",
    "lowest_rope_size",
    "lowest_colour",
    # --- New intents — Geographic analytics ---
    "city_sales",
    "country_sales",
    "customers_by_state",
    "state_order_count",
    # --- New intents — Advanced analytics ---
    "highest_customer_by_date",
    "rope_colour_by_state",
    "top_cities",
    "highest_order_year",
}

ALLOWED_METRICS = {
    "Quantity_KG",
    "Final_Price",
    "Order_ID"
}

# Required parameters for each intent.
# Parameters not listed here are optional for that intent.
INTENT_REQUIRED_PARAMS = {
    "yearly_sales": ["year"],
    "monthly_sales": ["year", "month"],
    "daily_sales": ["date"],
    "new_customers": ["year"],
    "sales_comparison": ["year1", "year2"],
    "best_sales_month": ["year"],
    "worst_sales_month": ["year"],
    "monthly_order_count": ["year"],
    "average_monthly_sales": ["year"],
    "monthly_trend": ["year"],
    "customer_orders": ["customer"],
    "customer_quantity": ["customer"],
    "highest_customer_by_date": ["date"],
    "rope_colour_by_state": ["state"],
    "state_order_count": ["state"],
    "top_customer_orders": [],
    "yearly_order_count": ["year"],
    "highest_quantity_year": [],
    "lowest_rope_size": [],
    "lowest_colour": [],
}

# Optional parameters that may appear with any intent.
OPTIONAL_PARAMS = {
    "year", "month", "date", "start_date", "end_date",
    "customer", "limit", "state", "city", "country",
    "rope_type", "rope_size", "colour", "customer_name",
    "metric",
}


def _is_valid_year(value, df):
    """Return (ok, message) for a year value.

    The value must be an integer and must exist in the dataset.
    """
    if type(value) is not int:
        return False, "Year must be an integer"
    if not df["Order_Date"].dt.year.eq(value).any():
        return False, f"No data available for year {value}"
    return True, ""


def _is_valid_month(value):
    """Return (ok, message) for a month value.

    The value must be an integer between 1 and 12.
    """
    if type(value) is not int or not 1 <= value <= 12:
        return False, "Month must be an integer between 1 and 12"
    return True, ""


def _is_valid_date(value, df):
    """Return (ok, message, parsed_timestamp) for a date value.

    The value must be parseable as a date and must exist in the dataset.
    """
    try:
        parsed = pd.to_datetime(value, errors="raise")
    except (ValueError, TypeError):
        return False, f"Invalid date format: {value}", None

    target = parsed.normalize()
    available_dates = df["Order_Date"].dt.normalize()
    if not (available_dates == target).any():
        return False, f"No data available for date {value}", None

    return True, "", parsed


def _is_positive_integer(value, name="limit"):
    """Return (ok, message) for a positive integer value."""
    if type(value) is not int or value <= 0:
        return False, f"{name} must be a positive integer"
    return True, ""


def _is_non_empty_string(value, name):
    """Return (ok, message) for a non-empty string value."""
    if not isinstance(value, str) or not value.strip():
        return False, f"{name} must be a non-empty string"
    return True, ""


def _is_valid_metric(value):
    """Return (ok, message) for a metric value."""
    if value is not None and value not in ALLOWED_METRICS:
        return False, (
            f"Invalid metric: {value}. "
            f"Allowed metrics: {sorted(ALLOWED_METRICS)}"
        )
    return True, ""


def validate_query(query, df):

    # Check whether query is a dictionary
    if not isinstance(query, dict):
        return False, "Invalid query format: query must be a dictionary"

    # Check intent
    intent = query.get("intent")

    if intent is None:
        return False, "Missing required parameter: intent"

    if intent not in SUPPORTED_INTENTS:
        return False, f"Unsupported question: intent '{intent}' is not recognized"

    # Check metric
    metric = query.get("metric")
    ok, msg = _is_valid_metric(metric)
    if not ok:
        return False, msg

    # Check required parameters for this intent
    required = INTENT_REQUIRED_PARAMS.get(intent, [])
    for param in required:
        if param not in query or query[param] is None:
            return False, f"Missing required parameter: {param}"

    # Validate year
    year = query.get("year")
    if year is not None:
        ok, msg = _is_valid_year(year, df)
        if not ok:
            return False, msg

    # Validate month
    month = query.get("month")
    if month is not None:
        ok, msg = _is_valid_month(month)
        if not ok:
            return False, msg

    # Validate date
    date = query.get("date")
    if date is not None:
        ok, msg, _ = _is_valid_date(date, df)
        if not ok:
            return False, msg

    # Validate start_date and end_date (date range)
    start_date = query.get("start_date")
    end_date = query.get("end_date")
    parsed_start = None
    parsed_end = None

    if start_date is not None:
        ok, msg, parsed_start = _is_valid_date(start_date, df)
        if not ok:
            return False, f"Invalid start_date: {msg}"

    if end_date is not None:
        ok, msg, parsed_end = _is_valid_date(end_date, df)
        if not ok:
            return False, f"Invalid end_date: {msg}"

    # Validate date range: start_date must be on or before end_date
    if parsed_start is not None and parsed_end is not None:
        if parsed_start > parsed_end:
            return False, "start_date must be on or before end_date"

    # Validate year1 and year2 for sales_comparison
    if intent == "sales_comparison":
        year1 = query.get("year1")
        year2 = query.get("year2")
        ok, msg = _is_valid_year(year1, df)
        if not ok:
            return False, msg
        ok, msg = _is_valid_year(year2, df)
        if not ok:
            return False, msg

    # Validate limit
    limit = query.get("limit")
    if limit is not None:
        ok, msg = _is_positive_integer(limit, "limit")
        if not ok:
            return False, msg

    # Validate customer name where applicable
    customer = query.get("customer")
    if customer is not None:
        ok, msg = _is_non_empty_string(customer, "customer")
        if not ok:
            return False, msg

    # Validate state where applicable
    state = query.get("state")
    if state is not None:
        ok, msg = _is_non_empty_string(state, "state")
        if not ok:
            return False, msg

    # Validate other text filter values where applicable
    for param_name in ("city", "country", "colour", "rope_type", "customer_name"):
        value = query.get(param_name)
        if value is not None:
            ok, msg = _is_non_empty_string(value, param_name)
            if not ok:
                return False, msg

    # Validate rope_size if present
    rope_size = query.get("rope_size")
    if rope_size is not None:
        if type(rope_size) is not int and type(rope_size) is not float:
            return False, "rope_size must be a number"

    return True, "Query validated successfully"
