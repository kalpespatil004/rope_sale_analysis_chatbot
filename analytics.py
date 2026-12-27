"""
Rope Manufacturing Sales Analytics Module

This module provides reusable Pandas functions for filtering and analyzing
rope sales data from an Excel dataset.

All analytics functions accept a pandas DataFrame as their first parameter
and use the shared filter_sales() function for consistent filtering. None of
the functions modify the original DataFrame.

Dataset columns (must not be renamed):
    Order_ID, Order_Date, City, State, Country, Customer_Name,
    Rope_Type, Rope_Size(mm), Colour, Quantity_KG, Unit_Price,
    Discount_Percent, Discount_Amount, Final_Price

Notes on Final_Price / revenue:
    Final_Price is a numeric column in the dataset. Where functions report
    "revenue" they sum Final_Price. Whether Final_Price represents true
    business revenue depends on your pricing model; this module treats it
    as the recorded sales value per order line.
"""

import pandas as pd


# ===========================================================================
# Core reusable filtering
# ===========================================================================

def filter_sales(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Filter the sales DataFrame using multiple conditions simultaneously.

    Parameters that are not provided (None) do not restrict the dataset.
    All supplied conditions must match (AND logic). Text-based filters use
    case-insensitive substring matching.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame. Must contain an 'Order_Date' column.
    year : int, optional
        Filter by calendar year of Order_Date.
    month : int, optional
        Filter by calendar month of Order_Date (1-12).
    date : str or datetime, optional
        Filter by an exact date. Order_Date must fall on this date.
    start_date : str or datetime, optional
        Filter by orders on or after this date (inclusive).
    end_date : str or datetime, optional
        Filter by orders on or before this date (inclusive).
    customer_name : str, optional
        Filter by customer name (case-insensitive substring match).
    rope_type : str, optional
        Filter by rope type (case-insensitive substring match).
    rope_size : int or float, optional
        Filter by exact rope size in mm.
    colour : str, optional
        Filter by rope colour (case-insensitive substring match).
    state : str, optional
        Filter by customer state (case-insensitive substring match).
    city : str, optional
        Filter by customer city (case-insensitive substring match).
    country : str, optional
        Filter by customer country (case-insensitive substring match).

    Returns
    -------
    pandas.DataFrame
        A copy of the filtered DataFrame. Returns an empty DataFrame if
        no records match. The original DataFrame is not modified.
    """
    # Work on a copy so the original DataFrame is never modified.
    result = df.copy()

    # Parse Order_Date once as datetime for all date-based filters.
    order_dates = pd.to_datetime(result["Order_Date"], errors="coerce")

    # Start with a mask that selects every row.
    mask = pd.Series(True, index=result.index)

    # --- Date-based filters -------------------------------------------------
    if year is not None:
        mask &= order_dates.dt.year == year

    if month is not None:
        if not 1 <= month <= 12:
            raise ValueError("month must be between 1 and 12")
        mask &= order_dates.dt.month == month

    if date is not None:
        try:
            target_date = pd.to_datetime(date).date()
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid date value: {date}") from exc
        mask &= order_dates.dt.date == target_date

    if start_date is not None:
        try:
            start = pd.to_datetime(start_date)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid start_date value: {start_date}") from exc
        mask &= order_dates >= start

    if end_date is not None:
        try:
            end = pd.to_datetime(end_date)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid end_date value: {end_date}") from exc
        mask &= order_dates <= end

    # --- Categorical / text filters (case-insensitive substring match) -----
    def _text_contains_mask(series, value):
        """Return a boolean mask for case-insensitive substring text match."""
        return (
            series.astype(str)
            .str.strip()
            .str.lower()
            .str.contains(str(value).strip().lower(), regex=False, na=False)
        )

    if customer_name is not None:
        mask &= _text_contains_mask(result["Customer_Name"], customer_name)

    if rope_type is not None:
        mask &= _text_contains_mask(result["Rope_Type"], rope_type)

    if rope_size is not None:
        mask &= result["Rope_Size(mm)"] == rope_size

    if colour is not None:
        mask &= _text_contains_mask(result["Colour"], colour)

    if state is not None:
        mask &= _text_contains_mask(result["State"], state)

    if city is not None:
        mask &= _text_contains_mask(result["City"], city)

    if country is not None:
        mask &= _text_contains_mask(result["Country"], country)

    return result[mask].copy()


def filter_by_period(df, year=None, month=None):
    """
    Backward-compatible wrapper around filter_sales for year/month filtering.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year : int, optional
        Filter by calendar year of Order_Date.
    month : int, optional
        Filter by calendar month of Order_Date (1-12).

    Returns
    -------
    pandas.DataFrame
        A copy of the filtered DataFrame.
    """
    return filter_sales(df, year=year, month=month)


# ===========================================================================
# General sales functions
# ===========================================================================

def get_total_quantity(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the total quantity of rope sold (in KG).

    Uses Quantity_KG summed over the (optionally filtered) dataset.

    Returns
    -------
    float or int
        Total Quantity_KG. Returns 0 for an empty filtered dataset.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return 0
    return filtered["Quantity_KG"].sum()


def get_total_orders(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the number of distinct orders.

    Orders are counted using Order_ID.nunique() so that multiple line items
    belonging to the same order are counted only once.

    Returns
    -------
    int
        Number of distinct orders. Returns 0 for an empty filtered dataset.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return 0
    return filtered["Order_ID"].nunique()


def get_average_quantity_per_order(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the average quantity of rope sold per order (KG per order).

    Calculated as total Quantity_KG divided by the number of distinct
    orders (Order_ID.nunique()).

    Returns
    -------
    float
        Average Quantity_KG per order. Returns 0 for an empty dataset or
        when there are no distinct orders.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return 0
    total_qty = filtered["Quantity_KG"].sum()
    total_orders = filtered["Order_ID"].nunique()
    if total_orders == 0:
        return 0
    return total_qty / total_orders


def get_yearly_sales(
    df,
    year,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the total quantity of rope sold in a given year.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year : int
        The calendar year to aggregate.
    month, date, ... : optional
        Additional filters applied on top of the year filter.

    Returns
    -------
    float or int
        Total Quantity_KG for the year. Returns 0 if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return 0
    return filtered["Quantity_KG"].sum()


def get_sales_comparison(
    df,
    year1,
    year2,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Compare rope sales quantity between two years.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year1 : int
        First year to compare.
    year2 : int
        Second year to compare.
    month, date, ... : optional
        Additional filters applied to both years.

    Returns
    -------
    dict
        Dictionary with quantity for each year, the difference, and the
        percentage change. Returns zeros for years with no matching data.
    """
    data1 = filter_sales(
        df,
        year=year1, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    data2 = filter_sales(
        df,
        year=year2, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )

    qty1 = data1["Quantity_KG"].sum() if not data1.empty else 0
    qty2 = data2["Quantity_KG"].sum() if not data2.empty else 0

    difference = qty2 - qty1
    percentage_change = (difference / qty1 * 100) if qty1 > 0 else None

    return {
        "year1": year1,
        "year2": year2,
        "quantity_kg_year1": qty1,
        "quantity_kg_year2": qty2,
        "difference": difference,
        "percentage_change": percentage_change,
    }


# ===========================================================================
# Monthly and daily sales functions
# ===========================================================================

def get_monthly_sales(
    df,
    year,
    month,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return sales summary for a specific month and year.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year : int
        Calendar year.
    month : int
        Calendar month (1-12).
    customer_name, rope_type, ... : optional
        Additional filters.

    Returns
    -------
    dict
        Dictionary with keys "quantity_kg", "revenue", "orders".
        Returns zeros for an empty filtered dataset.
    """
    filtered = filter_sales(
        df,
        year=year, month=month,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return {"quantity_kg": 0, "revenue": 0, "orders": 0}
    return {
        "quantity_kg": filtered["Quantity_KG"].sum(),
        "revenue": filtered["Final_Price"].sum(),
        "orders": filtered["Order_ID"].nunique(),
    }


def get_daily_sales(
    df,
    date,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return sales summary for a specific date.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    date : str or datetime
        The exact date to query.
    customer_name, rope_type, ... : optional
        Additional filters.

    Returns
    -------
    dict
        Dictionary with keys "quantity_kg", "revenue", "orders".
        Returns zeros for an empty filtered dataset or invalid date.
    """
    try:
        pd.to_datetime(date)
    except (ValueError, TypeError):
        return {"quantity_kg": 0, "revenue": 0, "orders": 0}

    filtered = filter_sales(
        df,
        date=date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return {"quantity_kg": 0, "revenue": 0, "orders": 0}
    return {
        "quantity_kg": filtered["Quantity_KG"].sum(),
        "revenue": filtered["Final_Price"].sum(),
        "orders": filtered["Order_ID"].nunique(),
    }


def get_monthly_trend(
    df,
    year,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return monthly quantity, revenue, and order totals for a given year.

    Groups the year's data by calendar month and aggregates Quantity_KG,
    Final_Price, and Order_ID.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year : int
        Calendar year to analyze.
    customer_name, rope_type, ... : optional
        Additional filters.

    Returns
    -------
    pandas.DataFrame
        Indexed by month (1-12) with columns Total_Quantity, Total_Revenue,
        Total_Orders. Returns an empty DataFrame if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return pd.DataFrame(
            columns=["Total_Quantity", "Total_Revenue", "Total_Orders"]
        )
    result = (
        filtered.groupby(filtered["Order_Date"].dt.month)
        .agg(
            Total_Quantity=("Quantity_KG", "sum"),
            Total_Revenue=("Final_Price", "sum"),
            Total_Orders=("Order_ID", "nunique"),
        )
        .sort_index()
    )
    return result


def get_best_sales_month(
    df,
    year,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the month with the highest total Quantity_KG for a given year.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year : int
        Calendar year to analyze.
    customer_name, rope_type, ... : optional
        Additional filters.

    Returns
    -------
    dict or None
        Dictionary with "month" and "quantity_kg". Returns None if no data.
    """
    filtered = filter_sales(
        df,
        year=year,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return None
    monthly = filtered.groupby(filtered["Order_Date"].dt.month)[
        "Quantity_KG"
    ].sum()
    best_month = monthly.idxmax()
    return {"month": int(best_month), "quantity_kg": monthly.max()}


def get_worst_sales_month(
    df,
    year,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the month with the lowest total Quantity_KG for a given year.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year : int
        Calendar year to analyze.
    customer_name, rope_type, ... : optional
        Additional filters.

    Returns
    -------
    dict or None
        Dictionary with "month" and "quantity_kg". Returns None if no data.
    """
    filtered = filter_sales(
        df,
        year=year,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return None
    monthly = filtered.groupby(filtered["Order_Date"].dt.month)[
        "Quantity_KG"
    ].sum()
    worst_month = monthly.idxmin()
    return {"month": int(worst_month), "quantity_kg": monthly.min()}


def get_monthly_order_count(
    df,
    year,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the number of distinct orders per month for a given year.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year : int
        Calendar year to analyze.
    customer_name, rope_type, ... : optional
        Additional filters.

    Returns
    -------
    pandas.Series
        Indexed by month (1-12), values are distinct order counts.
        Returns an empty Series if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return pd.Series(dtype=int)
    return (
        filtered.groupby(filtered["Order_Date"].dt.month)["Order_ID"]
        .nunique()
        .sort_index()
    )


def get_average_monthly_sales(
    df,
    year,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the average monthly Quantity_KG sold in a given year.

    The average is computed across months that have at least one order.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year : int
        Calendar year to analyze.
    customer_name, rope_type, ... : optional
        Additional filters.

    Returns
    -------
    float
        Average Quantity_KG per month. Returns 0 if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return 0
    monthly = (
        filtered.groupby(filtered["Order_Date"].dt.month)["Quantity_KG"]
        .sum()
    )
    if monthly.empty:
        return 0
    return monthly.mean()


# ===========================================================================
# Customer analytics functions
# ===========================================================================

def get_top_customers(
    df,
    limit=10,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the top customers ranked by total Quantity_KG purchased.

    Ranking uses the sum of Quantity_KG, not the number of orders.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    limit : int, optional
        Maximum number of customers to return (default 10).
    year, month, date, ... : optional
        Filters applied before ranking.

    Returns
    -------
    pandas.Series
        Indexed by Customer_Name, values are total Quantity_KG, sorted
        descending. Returns an empty Series if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        rope_type=rope_type, rope_size=rope_size,
        colour=colour, state=state, city=city, country=country,
    )
    if filtered.empty:
        return pd.Series(dtype=float)
    result = (
        filtered.groupby("Customer_Name")["Quantity_KG"]
        .sum()
        .sort_values(ascending=False)
        .head(limit)
    )
    return result


def get_customer_count(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the number of distinct customers.

    Uses Customer_Name.nunique(), not the number of rows.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before counting.

    Returns
    -------
    int
        Number of distinct customers. Returns 0 for an empty dataset.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return 0
    return filtered["Customer_Name"].nunique()


def get_new_customers(
    df,
    year,
    month=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return new customers acquired in a given year (and optionally month).

    A "new customer" is a customer whose first-ever Order_Date in the
    entire dataset falls within the selected year (and month, if provided).
    This is computed from the full dataset (not from the filtered period),
    so a customer who bought before the selected period is not counted as new.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame (full dataset).
    year : int
        Calendar year of the customer's first order.
    month : int, optional
        Calendar month of the customer's first order (1-12). If omitted,
        all new customers for the year are returned.
    customer_name, rope_type, ... : optional
        Additional filters applied when listing the customers.

    Returns
    -------
    pandas.Series
        Indexed by Customer_Name, values are their first Order_Date.
        Returns an empty Series if no new customers found.
    """
    # First-ever order date for every customer, computed on the full dataset.
    first_orders = df.groupby("Customer_Name")["Order_Date"].min()

    # Customers whose first order falls in the selected year (and month).
    new_customer_mask = first_orders.dt.year == year
    if month is not None:
        new_customer_mask &= first_orders.dt.month == month

    new_customers = first_orders[new_customer_mask].index

    if len(new_customers) == 0:
        return pd.Series(dtype="object")

    # Apply additional filters to the new customers' orders.
    filtered = filter_sales(
        df,
        year=year, month=month,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )

    # Keep only those new customers who appear in the filtered data.
    result = first_orders[
        first_orders.index.isin(new_customers) &
        first_orders.index.isin(filtered["Customer_Name"].unique())
    ]
    return result.sort_values()


def get_customer_orders(
    df,
    customer_name,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the number of distinct orders placed by a specific customer.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    customer_name : str
        Name of the customer (case-insensitive substring match).
    year, month, date, ... : optional
        Additional filters.

    Returns
    -------
    int
        Number of distinct orders. Returns 0 if the customer has no orders.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return 0
    return filtered["Order_ID"].nunique()


def get_customer_quantity(
    df,
    customer_name,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the total Quantity_KG purchased by a specific customer.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    customer_name : str
        Name of the customer (case-insensitive substring match).
    year, month, date, ... : optional
        Additional filters.

    Returns
    -------
    float or int
        Total Quantity_KG. Returns 0 if the customer has no orders.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return 0
    return filtered["Quantity_KG"].sum()


def get_lowest_quantity_customer(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the customer with the lowest total Quantity_KG purchased.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before ranking.

    Returns
    -------
    dict or None
        Dictionary with "customer" and "quantity_kg". Returns None if
        no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        rope_type=rope_type, rope_size=rope_size,
        colour=colour, state=state, city=city, country=country,
    )
    if filtered.empty:
        return None
    customer_qty = (
        filtered.groupby("Customer_Name")["Quantity_KG"].sum()
    )
    lowest_customer = customer_qty.idxmin()
    return {
        "customer": lowest_customer,
        "quantity_kg": customer_qty.min(),
    }


# ===========================================================================
# Product analytics functions
# ===========================================================================

def get_rope_type_sales(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return sales aggregated by rope type.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before grouping.

    Returns
    -------
    pandas.DataFrame
        Indexed by Rope_Type with columns Total_Quantity, Total_Revenue,
        Total_Orders, sorted by Total_Quantity descending.
        Returns an empty DataFrame if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return pd.DataFrame(
            columns=["Total_Quantity", "Total_Revenue", "Total_Orders"]
        )
    result = (
        filtered.groupby("Rope_Type")
        .agg(
            Total_Quantity=("Quantity_KG", "sum"),
            Total_Revenue=("Final_Price", "sum"),
            Total_Orders=("Order_ID", "nunique"),
        )
        .sort_values("Total_Quantity", ascending=False)
    )
    return result


def get_rope_size_sales(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return sales aggregated by rope size (mm).

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before grouping.
    rope_size : int or float, optional
        Filter by exact rope size in mm.

    Returns
    -------
    pandas.DataFrame
        Indexed by Rope_Size(mm) with columns Total_Quantity, Total_Revenue,
        Total_Orders, sorted by Total_Quantity descending.
        Returns an empty DataFrame if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour, state=state,
        city=city, country=country,
    )
    if filtered.empty:
        return pd.DataFrame(
            columns=["Total_Quantity", "Total_Revenue", "Total_Orders"]
        )
    result = (
        filtered.groupby("Rope_Size(mm)")
        .agg(
            Total_Quantity=("Quantity_KG", "sum"),
            Total_Revenue=("Final_Price", "sum"),
            Total_Orders=("Order_ID", "nunique"),
        )
        .sort_values("Total_Quantity", ascending=False)
    )
    return result


def get_colour_sales(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return sales aggregated by rope colour.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before grouping.
    colour : str, optional
        Filter by rope colour (case-insensitive substring match).

    Returns
    -------
    pandas.DataFrame
        Indexed by Colour with columns Total_Quantity, Total_Revenue,
        Total_Orders, sorted by Total_Quantity descending.
        Returns an empty DataFrame if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour, state=state,
        city=city, country=country,
    )
    if filtered.empty:
        return pd.DataFrame(
            columns=["Total_Quantity", "Total_Revenue", "Total_Orders"]
        )
    result = (
        filtered.groupby("Colour")
        .agg(
            Total_Quantity=("Quantity_KG", "sum"),
            Total_Revenue=("Final_Price", "sum"),
            Total_Orders=("Order_ID", "nunique"),
        )
        .sort_values("Total_Quantity", ascending=False)
    )
    return result


def get_top_rope_type(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    colour=None,
    state=None,
    city=None,
    country=None,
    metric="Quantity_KG",
):
    """
    Return the rope type with the highest total sales value.

    By default ranks by total Quantity_KG. If metric="Final_Price",
    ranks by total sales value instead.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before ranking.
    metric : str, optional
        Ranking metric: "Quantity_KG" (default) or "Final_Price".

    Returns
    -------
    dict or None
        Dictionary with "rope_type" and the ranking value. Returns None if
        no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return None
    if metric == "Final_Price":
        type_val = filtered.groupby("Rope_Type")["Final_Price"].sum()
        top_type = type_val.idxmax()
        return {"rope_type": top_type, "sales_value": type_val.max()}
    else:
        type_qty = filtered.groupby("Rope_Type")["Quantity_KG"].sum()
        top_type = type_qty.idxmax()
        return {"rope_type": top_type, "quantity_kg": type_qty.max()}


def get_top_rope_size(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the rope size (mm) with the highest total Quantity_KG sold.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before ranking.

    Returns
    -------
    dict or None
        Dictionary with "rope_size" and "quantity_kg". Returns None if
        no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        colour=colour, state=state, city=city, country=country,
    )
    if filtered.empty:
        return None
    size_qty = filtered.groupby("Rope_Size(mm)")["Quantity_KG"].sum()
    top_size = size_qty.idxmax()
    return {"rope_size": top_size, "quantity_kg": size_qty.max()}


def get_top_colour(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the rope colour with the highest total Quantity_KG sold.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before ranking.

    Returns
    -------
    dict or None
        Dictionary with "colour" and "quantity_kg". Returns None if
        no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, state=state, city=city, country=country,
    )
    if filtered.empty:
        return None
    colour_qty = filtered.groupby("Colour")["Quantity_KG"].sum()
    top_colour = colour_qty.idxmax()
    return {"colour": top_colour, "quantity_kg": colour_qty.max()}


# ===========================================================================
# Geographic analytics functions
# ===========================================================================

def get_state_sales(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    city=None,
    country=None,
):
    """
    Return sales aggregated by state.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before grouping.

    Returns
    -------
    pandas.DataFrame
        Indexed by State with columns Total_Quantity, Total_Revenue,
        Total_Orders, sorted by Total_Quantity descending.
        Returns an empty DataFrame if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        city=city, country=country,
    )
    if filtered.empty:
        return pd.DataFrame(
            columns=["Total_Quantity", "Total_Revenue", "Total_Orders"]
        )
    result = (
        filtered.groupby("State")
        .agg(
            Total_Quantity=("Quantity_KG", "sum"),
            Total_Revenue=("Final_Price", "sum"),
            Total_Orders=("Order_ID", "nunique"),
        )
        .sort_values("Total_Quantity", ascending=False)
    )
    return result


def get_city_sales(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    country=None,
):
    """
    Return sales aggregated by city.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before grouping.

    Returns
    -------
    pandas.DataFrame
        Indexed by City with columns Total_Quantity, Total_Revenue,
        Total_Orders, sorted by Total_Quantity descending.
        Returns an empty DataFrame if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, country=country,
    )
    if filtered.empty:
        return pd.DataFrame(
            columns=["Total_Quantity", "Total_Revenue", "Total_Orders"]
        )
    result = (
        filtered.groupby("City")
        .agg(
            Total_Quantity=("Quantity_KG", "sum"),
            Total_Revenue=("Final_Price", "sum"),
            Total_Orders=("Order_ID", "nunique"),
        )
        .sort_values("Total_Quantity", ascending=False)
    )
    return result


def get_country_sales(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
):
    """
    Return sales aggregated by country.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Filters applied before grouping.

    Returns
    -------
    pandas.DataFrame
        Indexed by Country with columns Total_Quantity, Total_Revenue,
        Total_Orders, sorted by Total_Quantity descending.
        Returns an empty DataFrame if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city,
    )
    if filtered.empty:
        return pd.DataFrame(
            columns=["Total_Quantity", "Total_Revenue", "Total_Orders"]
        )
    result = (
        filtered.groupby("Country")
        .agg(
            Total_Quantity=("Quantity_KG", "sum"),
            Total_Revenue=("Final_Price", "sum"),
            Total_Orders=("Order_ID", "nunique"),
        )
        .sort_values("Total_Quantity", ascending=False)
    )
    return result


def get_customers_by_state(
    df,
    state=None,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    city=None,
    country=None,
):
    """
    Return the number of distinct customers per state.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    state : str, optional
        If provided, only this state's customers are considered.
    year, month, date, ... : optional
        Additional filters.

    Returns
    -------
    pandas.Series
        Indexed by State, values are distinct customer counts.
        Returns an empty Series if no data matches.
    """
    filtered = filter_sales(
        df,
        state=state, year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        city=city, country=country,
    )
    if filtered.empty:
        return pd.Series(dtype=int)
    return (
        filtered.groupby("State")["Customer_Name"]
        .nunique()
        .sort_values(ascending=False)
    )


# ===========================================================================
# Advanced analytics functions
# ===========================================================================

def get_highest_customer_by_date(
    df,
    date,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the customer who purchased the highest Quantity_KG on a given date.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    date : str or datetime
        The exact date to query.
    customer_name, rope_type, ... : optional
        Additional filters (customer_name is usually omitted here since we
        are looking for the top customer).

    Returns
    -------
    dict or None
        Dictionary with "customer", "quantity_kg", and "date". Returns None
        if no data matches or the date is invalid.
    """
    try:
        pd.to_datetime(date)
    except (ValueError, TypeError):
        return None

    filtered = filter_sales(
        df,
        date=date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return None
    customer_qty = filtered.groupby("Customer_Name")["Quantity_KG"].sum()
    top_customer = customer_qty.idxmax()
    return {
        "customer": top_customer,
        "quantity_kg": customer_qty.max(),
        "date": date,
    }


def get_rope_colour_by_state(
    df,
    state,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    city=None,
    country=None,
):
    """
    Return the rope colour with the highest Quantity_KG sold in a state.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    state : str
        The state to analyze (case-insensitive substring match).
    year, month, date, ... : optional
        Additional filters.

    Returns
    -------
    dict or None
        Dictionary with "state", "colour", and "quantity_kg". Returns None
        if no data matches.
    """
    filtered = filter_sales(
        df,
        state=state, year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, city=city, country=country,
    )
    if filtered.empty:
        return None
    colour_qty = filtered.groupby("Colour")["Quantity_KG"].sum()
    top_colour = colour_qty.idxmax()
    return {
        "state": state,
        "colour": top_colour,
        "quantity_kg": colour_qty.max(),
    }


def get_top_cities(
    df,
    limit=10,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    country=None,
):
    """
    Return the top cities by total Quantity_KG purchased.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    limit : int, optional
        Maximum number of cities to return (default 10).
    year, month, date, ... : optional
        Additional filters.

    Returns
    -------
    pandas.Series
        Indexed by City, values are total Quantity_KG, sorted descending.
        Returns an empty Series if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, country=country,
    )
    if filtered.empty:
        return pd.Series(dtype=float)
    result = (
        filtered.groupby("City")["Quantity_KG"]
        .sum()
        .sort_values(ascending=False)
        .head(limit)
    )
    return result


def get_highest_order_year(
    df,
    year=None,
    month=None,
    date=None,
    start_date=None,
    end_date=None,
    customer_name=None,
    rope_type=None,
    rope_size=None,
    colour=None,
    state=None,
    city=None,
    country=None,
):
    """
    Return the year with the highest number of distinct orders.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year, month, date, ... : optional
        Additional filters applied before grouping by year.

    Returns
    -------
    dict or None
        Dictionary with "year" and "orders". Returns None if no data matches.
    """
    filtered = filter_sales(
        df,
        year=year, month=month, date=date,
        start_date=start_date, end_date=end_date,
        customer_name=customer_name, rope_type=rope_type,
        rope_size=rope_size, colour=colour,
        state=state, city=city, country=country,
    )
    if filtered.empty:
        return None
    yearly_orders = (
        filtered.groupby(filtered["Order_Date"].dt.year)["Order_ID"]
        .nunique()
    )
    top_year = yearly_orders.idxmax()
    return {"year": int(top_year), "orders": int(yearly_orders.max())}


def get_yearly_order_count(
    df,
    year,
):
    """
    Return the number of distinct orders in a specified year.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year : int
        Calendar year to count orders for.

    Returns
    -------
    int
        Number of distinct orders. Returns 0 if no data matches.
    """
    filtered = filter_sales(df, year=year)
    if filtered.empty:
        return 0
    return filtered["Order_ID"].nunique()


def get_highest_quantity_year(
    df,
):
    """
    Return the year with the highest total Quantity_KG sold.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.

    Returns
    -------
    dict or None
        Dictionary with "year" and "quantity_kg". Returns None if no data.
    """
    if df.empty:
        return None
    yearly_qty = df.groupby(df["Order_Date"].dt.year)["Quantity_KG"].sum()
    top_year = yearly_qty.idxmax()
    return {"year": int(top_year), "quantity_kg": int(yearly_qty.max())}


def get_top_customer_orders(
    df,
    limit=1,
    year=None,
    month=None,
):
    """
    Return the customer(s) with the highest number of distinct orders.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    limit : int, optional
        Maximum number of customers to return (default 1).
    year : int, optional
        Filter orders by calendar year.
    month : int, optional
        Filter orders by calendar month (1-12).

    Returns
    -------
    pandas.Series
        Indexed by Customer_Name, values are distinct order counts,
        sorted descending. Returns an empty Series if no data matches.
    """
    filtered = filter_sales(df, year=year, month=month)
    if filtered.empty:
        return pd.Series(dtype=int)
    result = (
        filtered.groupby("Customer_Name")["Order_ID"]
        .nunique()
        .sort_values(ascending=False)
        .head(limit)
    )
    return result


def get_lowest_rope_size(
    df,
):
    """
    Return the rope size (mm) with the lowest total Quantity_KG sold.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.

    Returns
    -------
    dict or None
        Dictionary with "rope_size" and "quantity_kg". Returns None if
        no data matches.
    """
    if df.empty:
        return None
    size_qty = df.groupby("Rope_Size(mm)")["Quantity_KG"].sum()
    lowest_size = size_qty.idxmin()
    return {"rope_size": lowest_size, "quantity_kg": int(size_qty.min())}


def get_lowest_colour(
    df,
):
    """
    Return the rope colour with the lowest total Quantity_KG sold.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.

    Returns
    -------
    dict or None
        Dictionary with "colour" and "quantity_kg". Returns None if
        no data matches.
    """
    if df.empty:
        return None
    colour_qty = df.groupby("Colour")["Quantity_KG"].sum()
    lowest_colour = colour_qty.idxmin()
    return {"colour": lowest_colour, "quantity_kg": int(colour_qty.min())}


def get_state_order_count(
    df,
    state=None,
    year=None,
    month=None,
):
    """
    Return the number of distinct orders from a state.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    state : str, optional
        Filter by state (case-insensitive substring match).
    year : int, optional
        Filter orders by calendar year.
    month : int, optional
        Filter orders by calendar month (1-12).

    Returns
    -------
    int
        Number of distinct orders. Returns 0 if no data matches.
    """
    filtered = filter_sales(df, state=state, year=year, month=month)
    if filtered.empty:
        return 0
    return filtered["Order_ID"].nunique()


def get_monthly_trend(
    df,
    year,
):
    """
    Return monthly quantity, revenue, and order totals for a specified year.

    All 12 months are included, using zero for months without sales.

    Parameters
    ----------
    df : pandas.DataFrame
        The sales DataFrame.
    year : int
        Calendar year to analyze.

    Returns
    -------
    pandas.DataFrame
        Indexed by month (1-12) with columns Total_Quantity, Total_Revenue,
        Total_Orders. Returns an empty DataFrame if no data matches.
    """
    filtered = filter_sales(df, year=year)
    if filtered.empty:
        return pd.DataFrame(
            columns=["Total_Quantity", "Total_Revenue", "Total_Orders"]
        )
    result = (
        filtered.groupby(filtered["Order_Date"].dt.month)
        .agg(
            Total_Quantity=("Quantity_KG", "sum"),
            Total_Revenue=("Final_Price", "sum"),
            Total_Orders=("Order_ID", "nunique"),
        )
        .reindex(range(1, 13), fill_value=0)
        .sort_index()
    )
    return result
