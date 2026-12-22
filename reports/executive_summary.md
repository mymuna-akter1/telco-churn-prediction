# Customer churn prediction — one page summary

## What this project asks
Which telecom customers are likely to leave, why, and what would it be worth for the company to act on it?

## Three findings

1. About 1 in 4 customers left in this sample (26.5%). Most of them are new customers on month-to-month contracts or fiber optic internet. For example, 42.7% of month-to-month customers left, compared to only 2.8% of two-year contract customers.

2. A simple logistic model can spot almost all customers who are about to leave. At our chosen threshold, it caught 97.9% of leavers in the test set (366 out of 374). The trade-off is that it also flags many customers who stay, so 70% of customers get contacted.

3. Under reasonable assumptions (offer cost 20, success rate 30%), contacting customers above 6% risk could earn about 54,012 per 1,000 customers on the test set, compared to 49,534 if everyone is contacted. If the offer is more expensive or less effective, using the model becomes much more important — for example, with cost 40 and success 10%, contacting everyone loses 16,163 per 1,000, while the model still earns 5,434.

## Three suggested actions

1. Start with the highest-risk groups first: month-to-month customers, fiber optic users, and people in their first year with the company.
2. Use the model score to prioritise who gets a retention offer instead of contacting everyone blindly.
3. Measure the real offer cost and real success rate inside the company before fixing the final contact threshold.

## Three caveats

1. This is a public sample dataset, not real company data. The numbers show how the method works, not a real profit forecast.
2. The model finds associations, not causes. It cannot prove why a customer leaves.
3. At the 6% threshold, 70% of customers are flagged for contact. If the retention team has limited capacity, a higher threshold is needed, which will lower recall.