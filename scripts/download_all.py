"""
Scan the entire ecg-inference-results DynamoDB table and dump it to CSV.

DynamoDB scans are paginated; the loop below follows LastEvaluatedKey
cursors until the table is exhausted. Output: ./all_results.csv at the
working directory. Use this when you want every pipeline + every
condition in one flat file (e.g. for the analysis notebook).
"""

import boto3
import pandas as pd
from boto3.dynamodb.conditions import Attr

dynamodb = boto3.resource("dynamodb", region_name="us-east-1")
table = dynamodb.Table("ecg-inference-results")

items = []
kwargs = {}
# Paginate. A single scan() call returns up to 1 MB of items; for a
# 6,000-row table that's usually a handful of pages.
while True:
    response = table.scan(**kwargs)
    items.extend(response["Items"])
    print(f"Fetched {len(items)} items so far...")
    if "LastEvaluatedKey" not in response:
        break
    kwargs["ExclusiveStartKey"] = response["LastEvaluatedKey"]

df = pd.DataFrame(items)
df.to_csv("all_results.csv", index=False)
print(f"Done. {len(df)} rows saved to all_results.csv")
