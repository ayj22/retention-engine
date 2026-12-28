"""What each figure and section on the screen is, why it matters and how it helps."""
from agent.explain import md

PROBLEM = "Discounts go to people who would have bought anyway, and reminders go to people who ignore them."

NOTES = {
    "Most customers to contact": ("The largest share of customers who may get a message.",
        "Too many messages make people unsubscribe.",
        "Lower it to reach only the customers where it pays most."),
    "Reminders to send": ("Customers for whom a plain reminder is the best action.",
        "A reminder costs almost nothing and gives away no margin.",
        "It is the size of your reminder list."),
    "Discounts to send": ("Customers for whom a discount is worth its cost.",
        "A discount to someone who would buy anyway is lost profit.",
        "It is the size of your discount list."),
    "Left alone": ("Customers who get no message.",
        "Contacting them would cost more than it brings.",
        "It protects margin and keeps people subscribed."),
    "Extra margin per customer": ("Extra profit per customer, compared with contacting nobody.",
        "It counts only what the messages caused.",
        "Multiply it by your customers to see the size of the prize."),
    "Who gets what": ("The most common action for each group of customers.",
        "It shows the logic, so you can check that it makes sense.",
        "Look for groups where you would have done something else."),
    "Against simpler rules": ("Profit per customer under this plan and under common simpler rules.",
        "A complex model must beat a simple rule to be worth having.",
        "If the bars are close, use the simpler rule."),
    "Look up a customer": ("One customer's history and the decision for them.",
        "People trust a plan when they can check a single case.",
        "Use it to answer “why did this person get a discount?”"),
    "Expected margin": ("Profit expected from this customer if you take this action.",
        "The highest of the three is the action chosen.",
        "The gap between them shows how clear the choice is."),
    "Brief": ("A short summary of the figures on this page, in plain words.",
        "Leaders need the point first, not a chart to decode.",
        "Copy it into a message. Any figure that is not in the facts is rejected."),
    "Contact list": ("Every customer with their planned action.",
        "A plan only pays once it is sent.",
        "Download it and load it into your email tool."),
}


def tip(name: str) -> str:
    """For the `help` of a Streamlit element."""
    return md(NOTES[name])
