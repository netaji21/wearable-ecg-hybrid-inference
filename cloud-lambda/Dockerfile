# Use AWS Lambda's official Python 3.12 base image.
# This image has the Lambda Runtime Interface baked in, so Lambda knows how to invoke our handler.
FROM public.ecr.aws/lambda/python:3.12

# Install Python dependencies first (this layer is cached unless requirements.txt changes,
# so subsequent rebuilds skip the slow tensorflow install).
COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Copy the model file and handler code.
# Done after pip install so model changes don't invalidate the deps layer.
COPY model/ ${LAMBDA_TASK_ROOT}/model/
COPY lambda_function.py ${LAMBDA_TASK_ROOT}/

# Tell Lambda which function in which file is the handler.
# Format: <filename without .py>.<function name>
CMD ["lambda_function.lambda_handler"]