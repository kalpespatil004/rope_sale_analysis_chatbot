import os
from openai import OpenAI

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)
def format_response(question, result):

    if result["status"] != "success":
        print("EXECUTION ERROR:", result["message"])
        return "Sorry, something went wrong while calculating the result."
    system_prompt = """
    You are a sales analytics chatbot for a rope
    manufacturing company.

    Answer the user's question using only the
    verified database result.

    Rules:
    1. Never invent numbers or facts.
    2. Do not perform additional calculations.
    3. Preserve exact numerical values.
    4. Use KG when describing rope quantity.
    5. Keep answers concise.
    """

    user_prompt = f"""
    Original question:
    {question}

    Verified database result:
    {result["data"]}

    Measurement unit: KG
    """

    completion = client.chat.completions.create(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        max_tokens=500,
        stream=False,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }
    )

    return completion.choices[0].message.content
