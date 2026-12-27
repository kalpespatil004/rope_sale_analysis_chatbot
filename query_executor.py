
import pandas as pd
import analytics


def _get_query_param(query, key, default=None):
    """Safely retrieve a parameter from the query dictionary."""
    return query.get(key, default)


def execute_query(query, df):

    intent = query.get("intent")

    try:

        # ------------------------------------------------------------------
        # Existing intents (backward compatible)
        # ------------------------------------------------------------------

        if intent == "total_quantity":
            result = analytics.get_total_quantity(
                df,
                start_date=query.get("start_date"),
                end_date=query.get("end_date"),
            )

        elif intent == "yearly_order_count":
            result = analytics.get_yearly_order_count(
                df,
                query["year"],
            )

        elif intent == "highest_quantity_year":
            result = analytics.get_highest_quantity_year(df)

        elif intent == "yearly_sales":
            result = analytics.get_yearly_sales(
                df,
                query["year"],
            )

        elif intent == "monthly_sales":
            result = analytics.get_monthly_sales(
                df,
                query["year"],
                query["month"],
            )

        elif intent == "daily_sales":
            result = analytics.get_daily_sales(
                df,
                query["date"],
            )

        elif intent == "top_customers":
            result = analytics.get_top_customers(
                df,
                limit=query.get("limit", 10),
                year=query.get("year"),
                month=query.get("month"),
            )

        elif intent == "customer_count":
            result = analytics.get_customer_count(
                df,
                year=query.get("year"),
                month=query.get("month"),
            )

        elif intent == "new_customers":
            result = analytics.get_new_customers(
                df,
                query["year"],
                month=query.get("month"),
            )

        elif intent == "rope_type_sales":
            result = analytics.get_rope_type_sales(df)

        elif intent == "rope_size_sales":
            result = analytics.get_rope_size_sales(
                df,
                year=query.get("year"),
                month=query.get("month"),
                rope_size=query.get("rope_size"),
            )

        elif intent == "state_sales":
            result = analytics.get_state_sales(df)

        # ------------------------------------------------------------------
        # New intents — General sales
        # ------------------------------------------------------------------

        elif intent == "total_orders":
            result = analytics.get_total_orders(df)

        elif intent == "average_quantity_per_order":
            result = analytics.get_average_quantity_per_order(
                df,
                year=query.get("year"),
                month=query.get("month"),
            )

        elif intent == "sales_comparison":
            result = analytics.get_sales_comparison(
                df,
                query["year1"],
                query["year2"],
            )

        # ------------------------------------------------------------------
        # New intents — Monthly and daily sales
        # ------------------------------------------------------------------

        elif intent == "best_sales_month":
            result = analytics.get_best_sales_month(df, query["year"])

        elif intent == "worst_sales_month":
            result = analytics.get_worst_sales_month(df, query["year"])

        elif intent == "monthly_order_count":
            result = analytics.get_monthly_order_count(df, query["year"])

        elif intent == "average_monthly_sales":
            result = analytics.get_average_monthly_sales(df, query["year"])

        elif intent == "monthly_trend":
            result = analytics.get_monthly_trend(df, query["year"])

        # ------------------------------------------------------------------
        # New intents — Customer analytics
        # ------------------------------------------------------------------

        elif intent == "customer_orders":
            result = analytics.get_customer_orders(
                df,
                query["customer"],
                year=query.get("year"),
                month=query.get("month"),
            )

        elif intent == "customer_quantity":
            result = analytics.get_customer_quantity(
                df,
                query["customer"],
                year=query.get("year"),
                month=query.get("month"),
            )

        elif intent == "lowest_quantity_customer":
            result = analytics.get_lowest_quantity_customer(df)

        elif intent == "top_customer_orders":
            result = analytics.get_top_customer_orders(
                df,
                limit=query.get("limit", 1),
                year=query.get("year"),
                month=query.get("month"),
            )

        # ------------------------------------------------------------------
        # New intents — Product analytics
        # ------------------------------------------------------------------

        elif intent == "colour_sales":
            result = analytics.get_colour_sales(
                df,
                year=query.get("year"),
                month=query.get("month"),
                colour=query.get("colour"),
            )

        elif intent == "top_rope_type":
            result = analytics.get_top_rope_type(
                df,
                metric=query.get("metric", "Quantity_KG"),
            )

        elif intent == "top_rope_size":
            result = analytics.get_top_rope_size(df)

        elif intent == "top_colour":
            result = analytics.get_top_colour(df)

        elif intent == "lowest_rope_size":
            result = analytics.get_lowest_rope_size(df)

        elif intent == "lowest_colour":
            result = analytics.get_lowest_colour(df)

        # ------------------------------------------------------------------
        # New intents — Geographic analytics
        # ------------------------------------------------------------------

        elif intent == "city_sales":
            result = analytics.get_city_sales(df)

        elif intent == "country_sales":
            result = analytics.get_country_sales(df)

        elif intent == "customers_by_state":
            result = analytics.get_customers_by_state(df)

        elif intent == "state_order_count":
            result = analytics.get_state_order_count(
                df,
                state=query["state"],
                year=query.get("year"),
                month=query.get("month"),
            )

        # ------------------------------------------------------------------
        # New intents — Advanced analytics
        # ------------------------------------------------------------------

        elif intent == "highest_customer_by_date":
            result = analytics.get_highest_customer_by_date(
                df,
                query["date"],
            )

        elif intent == "rope_colour_by_state":
            result = analytics.get_rope_colour_by_state(
                df,
                query["state"],
                year=query.get("year"),
                month=query.get("month"),
            )

        elif intent == "top_cities":
            result = analytics.get_top_cities(
                df,
                limit=query.get("limit", 10),
            )

        elif intent == "highest_order_year":
            result = analytics.get_highest_order_year(df)

        else:
            return {
                "status": "invalid",
                "message": "Unsupported query"
            }

        # Convert scalar results (numpy types) to Python scalars, but keep
        # DataFrames and Series intact so the response formatter receives
        # the full result.
        if isinstance(result, (pd.DataFrame, pd.Series)):
            data = result
        elif hasattr(result, "item"):
            data = result.item()
        else:
            data = result

        return {
            "status": "success",
            "data": data
        }

    except KeyError as e:
        return {
            "status": "error",
            "message": f"Missing required parameter: {e}"
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
