from typing import Optional, List
from agents.agent import Agent
from accessories.deals import Deal, Opportunity
from agents.scanner_agent import ScannerAgent
from agents.ensemble_agent import EnsembleAgent
from agents.messaging_agent import MessagingAgent
from openai import OpenAI
import json
import requests
import math
import os

class AutonomousPlanningAgent(Agent):
    name = "Autonomous Planning Agent"
    color = Agent.GREEN
    MODEL = "gpt-5.1"
    DEAL_THRESHOLD = 50
    MAX_ITERATIONS = 15

    def __init__(self, collection):
        """
        Create instances of the 3 Agents that this planner coordinates across
        """
        self.log("Autonomous Planning Agent is initializing")
        self.public_demo = os.getenv("PUBLIC_DEMO", "false").lower() == "true"
        self.scanner = ScannerAgent()
        self.ensemble = EnsembleAgent(collection)
        self.messenger = MessagingAgent()
        self.openai = OpenAI()
        self.memory = None
        self.opportunity = None
        self.scanned_deals: dict[str, Deal] = {}
        self.estimates: dict[str, float] = {}
        self.log("Autonomous Planning Agent is ready")

    def scan_the_internet_for_bargains(self) -> str:
        """
        Tool to scan the internet for bargains using Scanner Agent
        """
        self.log("Autonomous Planning agent is calling scanner")
        results = self.scanner.scan(memory=self.memory)

        self.scanned_deals.clear()
        self.estimates.clear()

        if not results:
            return "No deals found"

        for deal in results.deals:
            self.scanned_deals[deal.url] = deal

        return results.model_dump_json()

    def estimate_true_value(self, url: str) -> str:
        """
        Tool to estimate true value using Ensemble Agent
        """
        self.log("Autonomous Planning agent is estimating value via Ensemble Agent")

        deal = self.scanned_deals.get(url)

        if deal is None:
            return "Price estimation failed: product was not scanned."

        if url in self.estimates:
            return f"The estimated true value is {self.estimates[url]}"


        try:
            estimate = self.ensemble.price(deal.product_description)

            if not math.isfinite(estimate) or estimate <= 0:
                raise ValueError("Invalid ensemble estimate")

        except ValueError as e:
            self.log(f"Price estimation failed: {e}")
            return "Price estimation failed. Skip this product and do not notify the user about it."

        self.estimates[url] = estimate

        return f"The estimated true value of {deal.product_description} is {estimate}"
    
    def notify_user_of_deal(self, url: str) -> str:
        if self.opportunity:
            return "Notification skipped: user already notified."

        deal = self.scanned_deals.get(url)
        estimate = self.estimates.get(url)

        if deal is None or estimate is None:
            return "Notification rejected: product has not been scanned and evaluated."

        if not math.isfinite(deal.price) or deal.price <= 0:
            return "Notification rejected: invalid advertised price."

        discount = estimate - deal.price

        if discount <= self.DEAL_THRESHOLD:
            return (
                f"Notification not sent: the discount must "
                f"be more than ${self.DEAL_THRESHOLD}"
            )

        if not self.public_demo:
            self.log("Autonomous Planning agent is notifying user")

            try:
                self.messenger.notify(
                    deal.product_description,
                    deal.price,
                    estimate,
                    deal.url
                )
            except requests.exceptions.RequestException as e:
                self.log(f"Push notification failed: {type(e).__name__}")
                return "Notification failed due to an API or network error."
        else:
            self.log("Public demo: displaying opportunity without push notification")

        self.opportunity = Opportunity(
            deal=deal,
            estimate=estimate,
            discount=discount
        )

        if self.public_demo:
            return "Opportunity recorded for dashboard display. Push notifications are disabled in public demo mode."

        return "Notification sent ok"

    scan_function = {
        "name": "scan_the_internet_for_bargains",
        "description": "Returns top bargains scraped from the internet along with the price each item is being offered for",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    }

    estimate_function = {
        "name": "estimate_true_value",
        "description": "Estimate the value of a previously scanned product using its URL",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Exact product URL returned by the scanner",
                },
            },
            "required": ["url"],
            "additionalProperties": False,
        },
    }

    notify_function = {
        "name": "notify_user_of_deal",
        "description": "Notify the user about the best previously scanned and evaluated deal",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Exact URL of the evaluated product",
                },
            },
            "required": ["url"],
            "additionalProperties": False,
        },
    }

    def get_tools(self):
        """
        Return the json for the tools to be used
        """
        return [
            {"type": "function", "function": self.scan_function},
            {"type": "function", "function": self.estimate_function},
            {"type": "function", "function": self.notify_function},
        ]

    def handle_tool_call(self, message):
        """
        Actually call the tools associated with the message
        """
        mapping = {
            "scan_the_internet_for_bargains": self.scan_the_internet_for_bargains,
            "estimate_true_value": self.estimate_true_value,
            "notify_user_of_deal": self.notify_user_of_deal,
        }
        results = []
        for tool_call in message.tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            tool = mapping.get(tool_name)
            result = tool(**arguments) if tool else ""
            results.append({"role": "tool", "content": result, "tool_call_id": tool_call.id})
        return results

    system_message = "You find great deals on bargain products using your tools, and notify the user of the best bargain."
    user_message = """
    First, use your tool to scan the internet for bargain deals.
    Then use your estimation tool for each deal using its exact URL.

    Pick the single most compelling deal where the advertised price
    is more than $50 below its estimated value.

    Use the notification tool with the exact URL of that deal.

    If price estimation fails for a product, skip that product.
    Never notify the user about a product without a valid estimate.
    If no qualifying deal is found, do not send a notification.

    Reply OK after a successful notification, or report that no
    notification was sent.
    """
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    def plan(self, memory: List[str] = []) -> Optional[Opportunity]:
        """
        Run the full workflow, providing the LLM with tools to surface scraped deals to the user
        :param memory: a list of URLs that have been surfaced in the past
        :return: an Opportunity if one was surfaced, otherwise None
        """
        self.log("Autonomous Planning Agent is kicking off a run")
        self.memory = memory
        self.opportunity = None
        self.scanned_deals.clear()
        self.estimates.clear()
        messages = self.messages[:]
        for _ in range(self.MAX_ITERATIONS):
            response = self.openai.chat.completions.create(
                model=self.MODEL, messages=messages, tools=self.get_tools()
            )
            if response.choices[0].finish_reason == "tool_calls":
                message = response.choices[0].message
                results = self.handle_tool_call(message)
                messages.append(message)
                messages.extend(results)
            else:
                reply = response.choices[0].message.content
                self.log(
                    f"Autonomous Planning Agent completed with: {reply}"
                )
                return self.opportunity
        self.log("Autonomous Planning Agent reached the maximum iteration limit")

        return self.opportunity
