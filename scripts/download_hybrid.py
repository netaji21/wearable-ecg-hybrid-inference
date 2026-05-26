"""
Download only the hybrid-pipeline rows from DynamoDB.

Same as download_cloud.py but filters pipeline == "hybrid". Output:
./hybrid_results.csv. Includes the routing audit columns (route_decision,
route_reason, severity_zone) that exist only on hybrid rows. The final
print shows the route_decision breakdown per condition, which is a
useful sanity check that the routing policy did what you expected.
"""

import boto3
import pandas as pd
from boto3.dynamodb.conditions import Attr

dynamodb = boto3.resource("dynamodb", region_name="us-east-1")
table = dynamodb.Table("ecg-inference-results")

items = []
kwargs = {"FilterExpression": Attr("pipeline").eq("hybrid")}

while True:
    response = table.scan(**kwargs)
    items.extend(response["Items"])
    print(f"Fetched {len(items)} items so far...")
    if "LastEvaluatedKey" not in response:
        break
    kwargs["ExclusiveStartKey"] = response["LastEvaluatedKey"]

df = pd.DataFrame(items)
df.to_csv("hybrid_results.csv", index=False)
print(f"Done. {len(df)} rows saved to hybrid_results.csv")
print(df.groupby(["network_condition", "route_decision"]).size().to_string())
