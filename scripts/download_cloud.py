"""
Download only the cloud-pipeline rows from DynamoDB.

Same pagination pattern as download_all.py, with a FilterExpression so
the scan only returns rows where pipeline == "cloud". Output:
./cloud_results.csv. Useful for debugging the cloud pipeline in
isolation without pulling all 6,000 rows.

Note: FilterExpression filters AFTER reading the page from DynamoDB, so
the read cost is the same as a full scan. The filter is for convenience,
not efficiency.
"""

import boto3
import pandas as pd

REGION = "us-east-1"
TABLE = "ecg-inference-results"

dynamodb = boto3.resource("dynamodb", region_name=REGION)
table = dynamodb.Table(TABLE)

items = []
kwargs = {
    "FilterExpression": boto3.dynamodb.conditions.Attr("pipeline").eq("cloud")
}

while True:
    response = table.scan(**kwargs)
    items.extend(response["Items"])
    print(f"Fetched {len(items)} items so far...")
    if "LastEvaluatedKey" not in response:
        break
    kwargs["ExclusiveStartKey"] = response["LastEvaluatedKey"]

df = pd.DataFrame(items)
df.to_csv("cloud_results.csv", index=False)
print(f"Done. {len(df)} rows saved to cloud_results.csv")
print(df.groupby("network_condition").size().to_string())
