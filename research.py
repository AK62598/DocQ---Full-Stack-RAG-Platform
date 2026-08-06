import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

genai.configure(api_key=api_key)

model = genai.GenerativeModel("models/gemini-3.5-flash")


def planner_agent(topic):
    return f"""
1. Introduction
2. History
3. Applications
4. Advantages
5. Challenges
6. Future scope
"""


def writer_agent(topic, plan):

    prompt = f"""
Topic:

{topic}

Structure:

{plan}

Write a detailed report.
"""

    response = model.generate_content(prompt)

    return response.text