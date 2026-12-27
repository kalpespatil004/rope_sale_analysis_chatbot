from query_processor import processor
from query_validator import validate_query
from query_executor import execute_query
from response_formatter import format_response
import pandas as pd 

df = pd.read_excel("data/sales_data.xlsx")


def chatbot(question, df):

    # Step 1: Understand the question
    query = processor(question)

    # Step 2: Validate the query
    is_valid, message = validate_query(query, df)

    if not is_valid:
        return message

    # Step 3: Execute Pandas calculation
    result = execute_query(query, df)

    # Check execution result
    if result["status"] != "success":
        return "Sorry, something went wrong while calculating the result."

    # Step 4: Generate natural-language response
    answer = format_response(question, result)

    return answer
