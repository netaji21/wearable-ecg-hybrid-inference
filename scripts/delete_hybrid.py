"""
DESTRUCTIVE: delete every hybrid-pipeline row from DynamoDB.

Used during development to wipe a bad run before re-executing the hybrid
sweep. Targets pipeline == "hybrid" only, so the cloud and edge rows are
preserved. Cannot be undone — DynamoDB has no transactional rollback for
batch deletes.

There is NO confirmation prompt. Be sure before running.

Typical workflow:
    1. Spot a bug in adaptive_offloading.py mid-sweep.
    2. Fix it.
    3. Run this script to clear the partial hybrid results.
    4. Re-run: python run_experiments.py --pipeline hybrid
"""

import boto3
from boto3.dynamodb.conditions import Attr

dynamodb = boto3.resource("dynamodb", region_name="us-east-1")
table = dynamodb.Table("ecg-inference-results")

# Collect every hybrid row first so the delete pass works from a fixed
# list and doesn't race with concurrent writes.
items = []
kwargs = {"FilterExpression": Attr("pipeline").eq("hybrid")}

while True:
    response = table.scan(**kwargs)
    items.extend(response["Items"])
    if "LastEvaluatedKey" not in response:
        break
    kwargs["ExclusiveStartKey"] = response["LastEvaluatedKey"]

print(f"Found {len(items)} hybrid rows to delete...")

# batch_writer buffers up to 25 deletes per BatchWriteItem call and
# transparently retries on capacity throttling, which is what makes
# wiping thousands of rows tolerable on an on-demand table.
with table.batch_writer() as batch:
    for item in items:
        batch.delete_item(Key={
            "device_id": item["device_id"],
            "window_id": item["window_id"]
        })

print("Done.")
